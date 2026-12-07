package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"log"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync/atomic"
	"time"

	"github.com/klauspost/compress/zstd"
)

// Byte-compatible with pradolab/record/wal.py. The WAL format is the contract between this listener and
// everything downstream (compaction, replay, backtest, UI), so those keep working unchanged.
var walMagic = []byte("TGWAL1\n")

const (
	rowSize = 73 // struct "<24sqddqqqB"
	hourMs  = 3_600_000
)

type Trade struct {
	Symbol              string
	AggID               int64
	Price, Qty          float64
	FirstID, LastID, TS int64
	IsSell              bool
}

func walPath(root, exchange string, hour int64, tag string) string {
	dt := time.UnixMilli(hour).UTC()
	name := fmt.Sprintf("hour=%02d.wal", dt.Hour())
	if tag != "" {
		name = fmt.Sprintf("hour=%02d.%s.wal", dt.Hour(), tag)
	}
	return filepath.Join(root, "wal", "exchange="+exchange, "date="+dt.Format("2006-01-02"), name)
}

func encodeRows(rows []Trade) []byte {
	le := binary.LittleEndian
	buf := make([]byte, len(rows)*rowSize)
	for i, r := range rows {
		b := buf[i*rowSize : (i+1)*rowSize]
		copy(b[:24], r.Symbol) // zero padded; longer symbols are rejected when the universe is loaded
		le.PutUint64(b[24:], uint64(r.AggID))
		le.PutUint64(b[32:], math.Float64bits(r.Price))
		le.PutUint64(b[40:], math.Float64bits(r.Qty))
		le.PutUint64(b[48:], uint64(r.FirstID))
		le.PutUint64(b[56:], uint64(r.LastID))
		le.PutUint64(b[64:], uint64(r.TS))
		if r.IsSell {
			b[72] = 1
		}
	}
	return buf
}

type walWriter struct {
	root, exchange, tag string
	fsync               bool
	enc                 *zstd.Encoder
	checked             map[string]bool // files whose tail this process has validated
}

func newWalWriter(root, exchange, tag string) *walWriter {
	// SingleSegment always stores the content size; without it frames under 256 bytes (1-3 rows) omit it and
	// python-zstandard's decompress() rejects them as corrupt. Frames are at most 5000 rows (365 KB), so it is safe.
	enc, err := zstd.NewWriter(nil, zstd.WithEncoderLevel(zstd.SpeedDefault), zstd.WithSingleSegment(true), zstd.WithEncoderConcurrency(1))
	if err != nil {
		panic(err)
	}
	return &walWriter{root: root, exchange: exchange, tag: tag, fsync: true, enc: enc, checked: map[string]bool{}}
}

// write appends rows as one frame per UTC hour of trade time. Sorts rows in place.
func (w *walWriter) write(rows []Trade) error {
	sort.SliceStable(rows, func(i, j int) bool { return rows[i].TS < rows[j].TS })
	for start := 0; start < len(rows); {
		hour := rows[start].TS / hourMs * hourMs
		end := start + 1
		for end < len(rows) && rows[end].TS/hourMs*hourMs == hour {
			end++
		}
		if err := w.appendFrame(walPath(w.root, w.exchange, hour, w.tag), rows[start:end]); err != nil {
			return err
		}
		start = end
	}
	return nil
}

func (w *walWriter) appendFrame(path string, rows []Trade) error {
	body := w.enc.EncodeAll(encodeRows(rows), nil)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	if !w.checked[path] {
		if err := repairTail(path); err != nil { // never let a failed check stop writes: append as before
			log.Printf("WAL %s: tail check failed, appending anyway: %v", path, err)
		}
		w.checked[path] = true
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return err
	}
	frame := make([]byte, 0, len(walMagic)+12+len(body))
	if st.Size() == 0 {
		frame = append(frame, walMagic...)
	}
	frame = binary.LittleEndian.AppendUint32(frame, uint32(len(body)))
	frame = binary.LittleEndian.AppendUint32(frame, crc32.ChecksumIEEE(body))
	frame = binary.LittleEndian.AppendUint32(frame, uint32(len(rows)))
	frame = append(frame, body...)
	_, err = f.Write(frame) // one write per frame: a crash leaves at most a torn tail, which readers skip
	if err == nil && w.fsync {
		err = f.Sync()
	}
	return errors.Join(err, f.Close())
}

var zstdMagic = []byte{0x28, 0xb5, 0x2f, 0xfd}

// frameEnd returns the end of a CRC-valid frame starting at p, or -1. Writers never write empty frames, and
// twelve zero bytes (a zero-filled power-cut tail) would otherwise pass: crc32 of nothing is 0.
func frameEnd(b []byte, p int) int {
	if len(b)-p < 12 {
		return -1
	}
	n := int(binary.LittleEndian.Uint32(b[p:]))
	end := p + 12 + n
	if n == 0 || end > len(b) || crc32.ChecksumIEEE(b[p+12:end]) != binary.LittleEndian.Uint32(b[p+4:]) {
		return -1
	}
	return end
}

// goodEnd returns the offset just past the last CRC-valid frame. After a bad frame it resyncs at the next zstd
// magic that starts a valid frame, the same rule as read_wal, so good frames behind a bad one are kept.
func goodEnd(b []byte) int {
	good := len(walMagic)
	for p := good; p < len(b); {
		if end := frameEnd(b, p); end > 0 {
			good, p = end, end
			continue
		}
		if p+13 > len(b) {
			break
		}
		i := bytes.Index(b[p+13:], zstdMagic) // a candidate header starts at p+1 or later
		if i < 0 {
			break
		}
		p += 1 + i
	}
	return good
}

// keepLen returns how many bytes of a WAL file to keep: up to its last good frame, 0 for a torn first write
// (a cut or zero-filled magic), -1 if the header is not a WAL's. Same rule as wal.py _keep_len.
func keepLen(b []byte) int {
	if bytes.HasPrefix(b, walMagic) {
		return goodEnd(b)
	}
	if bytes.HasPrefix(walMagic, bytes.TrimRight(b, "\x00")) {
		return 0
	}
	return -1
}

// repairTail cuts a WAL back to the end of its last good frame. A power cut can leave a partial or zero-filled
// frame at the end; appending behind it would make readers take the next frame's bytes as its body.
// Only this process writes this file (one process per tag), so the length read is the length to compare.
func repairTail(path string) error {
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	good := keepLen(b)
	if good < 0 {
		aside := fmt.Sprintf("%s.corrupt-%d", path, time.Now().UnixMilli())
		log.Printf("WAL %s: NOT A WAL HEADER, moved to %s; starting a fresh file", path, aside)
		return os.Rename(path, aside)
	}
	if good == len(b) {
		return nil
	}
	log.Printf("WAL %s: cutting %d bytes of torn tail", path, len(b)-good)
	return os.Truncate(path, int64(good))
}

// recordLoop batches trades into the WAL (flush every batchRows or every flush interval) until in is closed.
func recordLoop(w *walWriter, in <-chan Trade, batchRows int, every time.Duration, written, failed *atomic.Int64) {
	batch := make([]Trade, 0, batchRows)
	tick := time.NewTicker(every)
	defer tick.Stop()
	flush := func() {
		if len(batch) == 0 {
			return
		}
		if w == nil { // no --record: count only (lag tests)
			written.Add(int64(len(batch)))
		} else if err := w.write(batch); err != nil {
			failed.Add(int64(len(batch)))
			log.Printf("WAL write failed, %d rows lost: %v", len(batch), err)
		} else {
			written.Add(int64(len(batch)))
		}
		batch = batch[:0]
	}
	for {
		select {
		case t, ok := <-in:
			if !ok {
				flush()
				return
			}
			batch = append(batch, t)
			if len(batch) >= batchRows {
				flush()
			}
		case <-tick.C:
			flush()
		}
	}
}
