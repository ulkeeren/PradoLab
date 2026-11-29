package main

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"hash/crc32"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/klauspost/compress/zstd"
)

// Produced by tgbot.record.wal.encode_rows for the same two rows (incl. a 16-byte UTF-8 symbol).
const pythonRows = "42544355534454000000000000000000000000000000000015cd5b07000000006666666636b6f740b81e85eb51b88e3fe803000000000000ea0300000000000003e5aa03a201000001e5b881e5ae89e4babae7949f5553445400000000000000002a000000000000008d28ed0dbe30893f0000000000709740070000000000000007000000000000006fe8aa03a201000000"

var rows = []Trade{
	{"BTCUSDT", 123456789, 97123.4, 0.015, 1000, 1002, 1795357861123, true},
	{"币安人生USDT", 42, 0.0123, 1500.0, 7, 7, 1795357861999, false},
}

func TestRowsMatchPython(t *testing.T) {
	if got := hex.EncodeToString(encodeRows(rows)); got != pythonRows {
		t.Fatalf("row bytes differ from the Python writer:\n got %s\nwant %s", got, pythonRows)
	}
}

func TestFrameRoundTrip(t *testing.T) {
	root := t.TempDir()
	w := newWalWriter(root, "x", "go")
	if err := w.write(append([]Trade(nil), rows...)); err != nil {
		t.Fatal(err)
	}
	if err := w.write(rows[:1]); err != nil { // second frame appends without a second magic
		t.Fatal(err)
	}
	path := walPath(root, "x", rows[0].TS/hourMs*hourMs, "go")
	if want := filepath.Join(root, "wal", "exchange=x", "date=2026-11-22", "hour=14.go.wal"); path != want {
		t.Fatalf("path %s, want %s", path, want)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.HasPrefix(b, walMagic) {
		t.Fatal("missing magic")
	}
	b = b[len(walMagic):]
	dec, _ := zstd.NewReader(nil)
	var nrows []int
	for len(b) > 0 {
		n, crc, nr := binary.LittleEndian.Uint32(b), binary.LittleEndian.Uint32(b[4:]), binary.LittleEndian.Uint32(b[8:])
		body := b[12 : 12+n]
		if crc32.ChecksumIEEE(body) != crc {
			t.Fatal("bad crc")
		}
		var h zstd.Header // python-zstandard's decompress() needs the content size in the frame header
		if err := h.Decode(body); err != nil || !h.HasFCS || h.FrameContentSize != uint64(nr)*rowSize {
			t.Fatalf("zstd header of a %d-row frame: %v, has content size %v", nr, err, h.HasFCS)
		}
		raw, err := dec.DecodeAll(body, nil)
		if err != nil || len(raw) != int(nr)*rowSize {
			t.Fatalf("frame: %v, %d bytes for %d rows", err, len(raw), nr)
		}
		nrows = append(nrows, int(nr))
		b = b[12+n:]
	}
	if !reflect.DeepEqual(nrows, []int{2, 1}) {
		t.Fatalf("frames %v", nrows)
	}
}

func TestPlanRefresh(t *testing.T) {
	set := func(s ...string) map[string]bool {
		m := map[string]bool{}
		for _, x := range s {
			m[x] = true
		}
		return m
	}
	added, removed, absent := planRefresh(set("A", "B"), set("A", "C"), map[string]int{}, 2)
	if !reflect.DeepEqual(added, []string{"C"}) || removed != nil || absent["B"] != 1 {
		t.Fatalf("first refresh: %v %v %v", added, removed, absent)
	}
	_, removed, absent = planRefresh(set("A", "B", "C"), set("A", "C"), absent, 2)
	if !reflect.DeepEqual(removed, []string{"B"}) || len(absent) != 0 {
		t.Fatalf("second refresh: %v %v", removed, absent)
	}
}

// go test -bench . -benchmem: CPU cost per message of the hot path (parse) and of the WAL (encode + compress).
func BenchmarkHandle(b *testing.B) {
	msg := []byte(`{"stream":"btcusdt@aggTrade","data":{"e":"aggTrade","E":1795357861200,"a":123456789,"s":"BTCUSDT","p":"97123.40","q":"0.015","nq":"0.015","f":1000,"l":1002,"T":1795357861123,"m":true}}`)
	s, st, out := newShard(0, []string{"BTCUSDT"}), &Stats{}, make(chan Trade, 1)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		s.lastAgg["BTCUSDT"] = 123456788
		s.handle(msg, out, st)
		<-out
		if i%4096 == 0 {
			st.drainLag()
		}
	}
}

func BenchmarkEncodeCompress1000(b *testing.B) {
	batch := make([]Trade, 1000)
	for i := range batch {
		batch[i] = Trade{"BTCUSDT", int64(i), 97123.4 + float64(i%7), 0.015, int64(i), int64(i), 1795357861123 + int64(i), i%3 == 0}
	}
	w := newWalWriter(b.TempDir(), "x", "")
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		w.enc.EncodeAll(encodeRows(batch), nil)
	}
}
