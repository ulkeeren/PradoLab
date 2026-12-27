package main

// tgfeed book --root E:\tgdata [--log-file E:\tgdata\logs\book.log]
//
// Records the best 20 bids and asks of 20 perps, twice a second, day and night (TG-75; in Go since TG-88). A process of
// its own, on a connection of its own: the trade recorder does not know about it. `python -m pradolab.record.book` starts it
// and describes the files.

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/gorilla/websocket"
	"github.com/parquet-go/parquet-go"
)

// The 20 busiest USD-M perps of 2026-12-25 with gold and the Nasdaq 100 always in: fixed, because a list that follows the
// market would leave holes in every coin's history.
var bookSymbols = []string{"BTCUSDT", "ETHUSDT", "XAUUSDT", "QQQUSDT", "SOXLUSDT", "ZECUSDT", "ANTUSDT", "SOLUSDT", "XRPUSDT",
	"SNDKUSDT", "NVDAUSDT", "SKHYNIXUSDT", "XAGUSDT", "SOXSUSDT", "KORUUSDT", "HYPEUSDT", "SKYAIUSDT", "MUUSDT", "BZUSDT", "BTWUSDT"}

const (
	bookBase   = "wss://fstream.binance.com/public/stream?streams="
	bookPartMs = 300_000          // a file every five minutes: a power cut costs that much at most
	bookSilent = 15 * time.Second // BTC alone sends two messages a second: this long without any means the connection is dead
	bookRcvbuf = 256 << 10        // small, so that the line never delivers a burst next to the trade recorder
	bookFree   = 20 << 30         // below this the disk belongs to the trade recorder
	bookKeep   = 12               // parts held in memory while the disk refuses them
)

func bookURL() string {
	s := make([]string, len(bookSymbols))
	for i, sym := range bookSymbols {
		s[i] = strings.ToLower(sym) + "@depth20@500ms"
	}
	return bookBase + strings.Join(s, "/")
}

type bookLevel struct{ price, qty float64 }

func (l *bookLevel) UnmarshalJSON(b []byte) error {
	var s [2]string
	if err := json.Unmarshal(b, &s); err != nil {
		return err
	}
	var err1, err2 error
	l.price, err1 = strconv.ParseFloat(s[0], 64)
	l.qty, err2 = strconv.ParseFloat(s[1], 64)
	return errors.Join(err1, err2)
}

type bookSnapshot struct {
	Type   string      `json:"e"` // these two only so that encoding/json, which matches names without case, keeps them apart
	Sent   int64       `json:"E"`
	Symbol string      `json:"s"`
	TS     int64       `json:"T"` // the exchange's time of the snapshot, UTC ms
	Bids   []bookLevel `json:"b"` // best first
	Asks   []bookLevel `json:"a"`
}

func parseBook(raw []byte) (bookSnapshot, error) {
	var m struct {
		Data bookSnapshot `json:"data"`
	}
	if err := json.Unmarshal(raw, &m); err != nil {
		return m.Data, err
	}
	if m.Data.Symbol == "" || m.Data.TS == 0 {
		return m.Data, fmt.Errorf("not a book: %.200s", raw)
	}
	return m.Data, nil
}

type bookRow struct {
	Symbol string  `parquet:"symbol,dict,zstd"`
	TS     int64   `parquet:"ts,dict,zstd"`
	Bid    bool    `parquet:"bid,zstd"`
	Level  int8    `parquet:"level,dict,zstd"`
	Price  float64 `parquet:"price,dict,zstd"`
	Qty    float64 `parquet:"qty,dict,zstd"`
}

func bookPath(root string, ts int64) string {
	at := time.UnixMilli(ts).UTC()
	return filepath.Join(root, "book", "exchange=binance_futures", at.Format("date=2006-01-02"), at.Format("hour=15"), fmt.Sprintf("part-%d.parquet", ts))
}

// writeBook stores one part, one row per level, sorted by symbol, time, side and level. It is there whole or not at all.
func writeBook(root string, part []bookSnapshot, minFree uint64) (string, int64, error) {
	if free, err := freeBytes(root); err != nil || free < minFree {
		return "", 0, errors.Join(err, fmt.Errorf("%.1f GB free on %s", float64(free)/(1<<30), root))
	}
	path := bookPath(root, part[0].TS)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return "", 0, err
	}
	f, err := os.Create(path + ".tmp")
	if err != nil {
		return "", 0, err
	}
	sorted := slices.Clone(part)
	slices.SortStableFunc(sorted, func(a, b bookSnapshot) int {
		return cmp.Or(strings.Compare(a.Symbol, b.Symbol), cmp.Compare(a.TS, b.TS))
	})
	w := parquet.NewGenericWriter[bookRow](f)
	var rows []bookRow
	for _, s := range sorted {
		rows = rows[:0]
		for i, side := range [][]bookLevel{s.Bids, s.Asks} {
			for k, l := range side {
				rows = append(rows, bookRow{s.Symbol, s.TS, i == 0, int8(k), l.price, l.qty})
			}
		}
		if _, werr := w.Write(rows); werr != nil {
			err = errors.Join(err, werr)
			break
		}
	}
	err = errors.Join(err, w.Close(), f.Sync())
	size, _ := f.Seek(0, io.SeekEnd)
	if err = errors.Join(err, f.Close()); err == nil {
		err = os.Rename(path+".tmp", path)
	}
	return path, size, err
}

// bookWriter writes the parts, oldest first. What the disk refuses waits for the next part, bookKeep of them at most.
type bookWriter struct {
	root    string
	minFree uint64
	waiting [][]bookSnapshot
}

func (w *bookWriter) flush() {
	for len(w.waiting) > 0 {
		part := w.waiting[0]
		path, size, err := writeBook(w.root, part, w.minFree)
		if err != nil {
			log.Printf("not written, %d parts wait: %v", len(w.waiting), err)
			for len(w.waiting) > bookKeep {
				log.Printf("lost: the %d snapshots from %d on", len(w.waiting[0]), w.waiting[0][0].TS)
				w.waiting = w.waiting[1:]
			}
			return
		}
		w.waiting = w.waiting[1:]
		symbols, ts, silence := map[string]bool{}, make([]int64, len(part)), int64(0)
		for i, s := range part {
			symbols[s.Symbol], ts[i] = true, s.TS
		}
		slices.Sort(ts)
		for i := range ts[1:] {
			silence = max(silence, ts[i+1]-ts[i])
		}
		log.Printf("%s: %d snapshots of %d symbols, longest silence %.1f s, %d KB", filepath.Base(path), len(part), len(symbols), float64(silence)/1e3, size/1024)
	}
}

type bookRecorder struct {
	url          string
	silent, wait time.Duration // wait: before the first retry, then twice as long each time
	w            *bookWriter
}

// run listens until ctx ends; it connects again after an error, Binance's daily disconnect or a silence.
func (r *bookRecorder) run(ctx context.Context) {
	parts, written := make(chan []bookSnapshot, bookKeep), make(chan struct{})
	go func() { // the disk never holds up the connection
		defer close(written)
		for p := range parts {
			r.w.waiting = append(r.w.waiting, p)
			p = nil
			r.w.flush()
			debug.FreeOSMemory() // writing takes three times what listening does, and Go would keep it
		}
	}()
	var part []bookSnapshot
	wait := r.wait
	for {
		err := r.session(ctx, func(s bookSnapshot) {
			wait = r.wait
			if len(part) > 0 && s.TS/bookPartMs > part[0].TS/bookPartMs {
				parts <- part
				part = make([]bookSnapshot, 0, len(part)+len(part)/8)
			}
			part = append(part, s)
		})
		if ctx.Err() == nil {
			log.Printf("connection lost (%v), next try in %v", err, wait)
			select {
			case <-ctx.Done():
			case <-time.After(wait):
			}
			wait = min(wait*2, time.Minute)
		}
		if ctx.Err() != nil {
			break
		}
	}
	if len(part) > 0 { // keep what is in memory
		parts <- part
	}
	close(parts)
	<-written
}

func (r *bookRecorder) session(ctx context.Context, take func(bookSnapshot)) error {
	dial := &net.Dialer{Timeout: 15 * time.Second, Control: func(_, _ string, c syscall.RawConn) error { // the window has to be set before it connects
		var err error
		return errors.Join(c.Control(func(fd uintptr) { err = receiveBuffer(fd, bookRcvbuf) }), err)
	}}
	d := websocket.Dialer{HandshakeTimeout: 15 * time.Second, Proxy: http.ProxyFromEnvironment, EnableCompression: true, NetDialContext: dial.DialContext}
	c, _, err := d.DialContext(ctx, r.url, nil)
	if err != nil {
		return err
	}
	defer c.Close()
	defer context.AfterFunc(ctx, func() { c.Close() })() // unblocks the read on shutdown
	log.Printf("connected")
	for {
		c.SetReadDeadline(time.Now().Add(r.silent))
		_, raw, err := c.ReadMessage()
		if err != nil {
			return err
		}
		s, err := parseBook(raw)
		if err != nil {
			return err
		}
		take(s)
	}
}

func bookMain(args []string) {
	fs := flag.NewFlagSet("tgfeed book", flag.ExitOnError)
	root := fs.String("root", "", "data directory, e.g. E:\\tgdata")
	logFile := fs.String("log-file", "", "log here instead of the console")
	withParent := fs.Bool("with-parent", false, "end when the program that started this one ends (its end of our standard input closes)")
	fs.Parse(args)
	if *root == "" {
		log.Fatal("--root is needed")
	}
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)
	if *logFile != "" { // shortcut: not rotated, 10 MB a year; rotate it when it logs more than a line per part
		f, err := os.OpenFile(*logFile, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
		if err != nil {
			log.Fatal(err)
		}
		log.SetOutput(f)
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	if *withParent {
		go func() { io.Copy(io.Discard, os.Stdin); cancel() }()
	}
	(&bookRecorder{url: bookURL(), silent: bookSilent, wait: time.Second, w: &bookWriter{root: *root, minFree: bookFree}}).run(ctx)
}
