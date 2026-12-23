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

// Produced by pradolab.record.wal.encode_rows for the same two rows (incl. a 16-byte UTF-8 symbol).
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

// readFrames parses a WAL strictly (no skipping) and returns the agg ids, failing on any bad frame.
func readFrames(t *testing.T, path string) []int64 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil || !bytes.HasPrefix(b, walMagic) {
		t.Fatalf("read %s: %v", path, err)
	}
	dec, _ := zstd.NewReader(nil)
	var ids []int64
	for b = b[len(walMagic):]; len(b) > 0; {
		if len(b) < 12 {
			t.Fatalf("%d stray bytes at the end", len(b))
		}
		n, crc := int(binary.LittleEndian.Uint32(b)), binary.LittleEndian.Uint32(b[4:])
		if n == 0 || 12+n > len(b) || crc32.ChecksumIEEE(b[12:12+n]) != crc {
			t.Fatal("bad frame")
		}
		raw, err := dec.DecodeAll(b[12:12+n], nil)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < len(raw); i += rowSize {
			ids = append(ids, int64(binary.LittleEndian.Uint64(raw[i+24:])))
		}
		b = b[12+n:]
	}
	return ids
}

func trade(id int64) Trade { return Trade{"BTCUSDT", id, 1, 1, id, id, rows[0].TS + id, false} }

func TestRestartCutsTornTail(t *testing.T) {
	root := t.TempDir()
	path := walPath(root, "x", rows[0].TS/hourMs*hourMs, "A")
	w := newWalWriter(root, "x", "A")
	for _, id := range []int64{1, 2} {
		if err := w.write([]Trade{trade(id)}); err != nil {
			t.Fatal(err)
		}
	}
	b, _ := os.ReadFile(path)
	os.WriteFile(path, b[:len(b)-5], 0o644) // power cut mid-frame
	w = newWalWriter(root, "x", "A")        // restart in the same hour, same tag
	for _, id := range []int64{3, 4} {
		if err := w.write([]Trade{trade(id)}); err != nil {
			t.Fatal(err)
		}
	}
	if got := readFrames(t, path); !reflect.DeepEqual(got, []int64{1, 3, 4}) {
		t.Fatalf("ids %v", got)
	}
}

func TestRepairKeepsGoodFramesBehindABadOne(t *testing.T) {
	root := t.TempDir()
	path := walPath(root, "x", rows[0].TS/hourMs*hourMs, "A")
	w := newWalWriter(root, "x", "A")
	w.write([]Trade{trade(1)})
	w.write([]Trade{trade(2)})
	b, _ := os.ReadFile(path)
	later := w.enc.EncodeAll(encodeRows([]Trade{trade(3)}), nil)
	frame := binary.LittleEndian.AppendUint32(nil, uint32(len(later)))
	frame = binary.LittleEndian.AppendUint32(frame, crc32.ChecksumIEEE(later))
	frame = binary.LittleEndian.AppendUint32(frame, 1)
	// a file from before TG-22: frame 2 torn, then a restart appended frame 3 behind it, then another torn tail
	os.WriteFile(path, append(append(append(b[:len(b)-5:len(b)-5], frame...), later...), 1, 2, 3), 0o644)
	if err := newWalWriter(root, "x", "A").write([]Trade{trade(4)}); err != nil {
		t.Fatal(err)
	}
	b, _ = os.ReadFile(path)
	if end := goodEnd(b); end != len(b) {
		t.Fatalf("good end %d of %d", end, len(b))
	}
	if !bytes.HasSuffix(b, w.enc.EncodeAll(encodeRows([]Trade{trade(4)}), nil)) || bytes.Count(b, frame) != 1 {
		t.Fatal("frame 3 lost or frame 4 not appended")
	}
}

func TestRepairTornMagic(t *testing.T) {
	root := t.TempDir()
	path := walPath(root, "x", rows[0].TS/hourMs*hourMs, "A")
	os.MkdirAll(filepath.Dir(path), 0o755)
	os.WriteFile(path, walMagic[:3], 0o644)
	if err := newWalWriter(root, "x", "A").write([]Trade{trade(1)}); err != nil {
		t.Fatal(err)
	}
	if got := readFrames(t, path); !reflect.DeepEqual(got, []int64{1}) {
		t.Fatalf("ids %v", got)
	}
}

// NTFS can leave a power-cut tail full of zeros instead of cutting it short.
func TestZeroFilledTails(t *testing.T) {
	two := func() (string, string, int) {
		root := t.TempDir()
		path := walPath(root, "x", rows[0].TS/hourMs*hourMs, "A")
		w := newWalWriter(root, "x", "A")
		w.write([]Trade{trade(1)})
		w.write([]Trade{trade(2)})
		b, _ := os.ReadFile(path)
		return root, path, len(walMagic) + 12 + int(binary.LittleEndian.Uint32(b[len(walMagic):])) // end of frame 1
	}
	zeros := func(n int) []byte { return make([]byte, n) }
	cases := []struct {
		name string
		mess func(path string, frame1End int) // damage the file
		want []int64
	}{
		{"zero tail after good frames", func(p string, _ int) {
			b, _ := os.ReadFile(p)
			os.WriteFile(p, append(b, zeros(4096)...), 0o644)
		}, []int64{1, 2, 3}},
		{"header intact, zero body", func(p string, e int) {
			b, _ := os.ReadFile(p)
			os.WriteFile(p, append(b[:e+12:e+12], zeros(len(b)-e-12)...), 0o644)
		}, []int64{1, 3}},
		{"all-zero first write", func(p string, _ int) { os.WriteFile(p, zeros(300), 0o644) }, []int64{3}},
		{"torn magic, then zeros", func(p string, _ int) {
			os.WriteFile(p, append(walMagic[:3:3], zeros(50)...), 0o644)
		}, []int64{3}},
		{"magic, then zeros", func(p string, _ int) {
			os.WriteFile(p, append(walMagic[:len(walMagic):len(walMagic)], zeros(12)...), 0o644)
		}, []int64{3}},
	}
	for _, c := range cases {
		root, path, e := two()
		c.mess(path, e)
		if err := newWalWriter(root, "x", "A").write([]Trade{trade(3)}); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if got := readFrames(t, path); !reflect.DeepEqual(got, c.want) {
			t.Fatalf("%s: ids %v, want %v", c.name, got, c.want)
		}
	}
}

func TestUnreadableHeaderIsMovedAside(t *testing.T) {
	root := t.TempDir()
	path := walPath(root, "x", rows[0].TS/hourMs*hourMs, "A")
	os.MkdirAll(filepath.Dir(path), 0o755)
	os.WriteFile(path, []byte("garbage that is not a WAL"), 0o644)
	if err := newWalWriter(root, "x", "A").write([]Trade{trade(1)}); err != nil {
		t.Fatal(err)
	}
	if got := readFrames(t, path); !reflect.DeepEqual(got, []int64{1}) {
		t.Fatalf("ids %v", got)
	}
	aside, _ := filepath.Glob(path + ".corrupt-*")
	if len(aside) != 1 {
		t.Fatalf("moved aside: %v", aside)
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
			s.drainLag()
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
