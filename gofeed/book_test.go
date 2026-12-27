package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/parquet-go/parquet-go"
)

const bookT0 = 1_798_156_800_000 // 2026-12-25 00:00 UTC

// bookMessage is a snapshot of three levels a side as Binance sends it.
func bookMessage(symbol string, ts int64, bid float64) string {
	var b, a []string
	for k := range 3 {
		b = append(b, fmt.Sprintf(`["%g","%d"]`, bid-float64(k), k+1))
		a = append(a, fmt.Sprintf(`["%g","2.5"]`, bid+0.5+float64(k)))
	}
	return fmt.Sprintf(`{"stream":"%s@depth20@500ms","data":{"e":"depthUpdate","E":%d,"T":%d,"s":"%s","U":1,"u":2,"pu":0,"b":[%s],"a":[%s]}}`,
		strings.ToLower(symbol), ts+3, ts, symbol, strings.Join(b, ","), strings.Join(a, ","))
}

func bookOf(t *testing.T, symbol string, ts int64, bid float64) bookSnapshot {
	t.Helper()
	s, err := parseBook([]byte(bookMessage(symbol, ts, bid)))
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func bookFiles(t *testing.T, root string) (names []string) {
	t.Helper()
	filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			names = append(names, p)
		}
		return err
	})
	return names
}

func TestBookOneRowPerLevelSortedBySymbolAndTime(t *testing.T) {
	root := t.TempDir()
	path, _, err := writeBook(root, []bookSnapshot{bookOf(t, "ETHUSDT", bookT0+500, 10), bookOf(t, "BTCUSDT", bookT0+700, 100), bookOf(t, "ETHUSDT", bookT0, 9)}, 1)
	if err != nil {
		t.Fatal(err)
	}
	rel, _ := filepath.Rel(root, path)
	if want := fmt.Sprintf("book/exchange=binance_futures/date=2026-12-25/hour=00/part-%d.parquet", bookT0+500); filepath.ToSlash(rel) != want {
		t.Fatalf("%s, want %s", rel, want)
	}
	rows, err := parquet.ReadFile[bookRow](path)
	if err != nil || len(rows) != 18 {
		t.Fatalf("%d rows, %v", len(rows), err)
	}
	want := []bookRow{{"BTCUSDT", bookT0 + 700, true, 0, 100, 1}, {"BTCUSDT", bookT0 + 700, true, 1, 99, 2}, {"BTCUSDT", bookT0 + 700, true, 2, 98, 3},
		{"BTCUSDT", bookT0 + 700, false, 0, 100.5, 2.5}, {"BTCUSDT", bookT0 + 700, false, 1, 101.5, 2.5}, {"BTCUSDT", bookT0 + 700, false, 2, 102.5, 2.5}}
	if !reflect.DeepEqual(rows[:6], want) {
		t.Fatalf("%v", rows[:6])
	}
	if a, b := rows[6], rows[12]; a.Symbol != "ETHUSDT" || a.TS != bookT0 || b.TS != bookT0+500 {
		t.Fatalf("%v %v", a, b)
	}
	if n := len(bookFiles(t, root)); n != 1 { // nothing left of the .tmp
		t.Fatalf("%d files", n)
	}
}

func TestBookEmptySideIsNoRow(t *testing.T) {
	s := bookOf(t, "QQQUSDT", bookT0, 100)
	s.Bids = nil
	path, _, err := writeBook(t.TempDir(), []bookSnapshot{s}, 1)
	rows, rerr := parquet.ReadFile[bookRow](path)
	if errors.Join(err, rerr) != nil || len(rows) != 3 || rows[0].Bid || rows[0].Level != 0 {
		t.Fatalf("%v %v %v", rows, err, rerr)
	}
}

func TestBookNonsenseIsNoSnapshot(t *testing.T) {
	for _, raw := range []string{`{"error":{"code":1}}`, `[]`, `x`, strings.Replace(bookMessage("BTCUSDT", bookT0, 100), `"99"`, `"n"`, 1)} {
		if s, err := parseBook([]byte(raw)); err == nil {
			t.Errorf("%s: %v", raw, s)
		}
	}
}

func TestBookWhatTheDiskRefusesIsWrittenLaterAndTheOldestGoes(t *testing.T) {
	root := t.TempDir()
	w := &bookWriter{root: root, minFree: 1 << 60} // a full disk
	for k := range int64(bookKeep + 2) {
		w.waiting = append(w.waiting, []bookSnapshot{bookOf(t, "BTCUSDT", bookT0+k*bookPartMs, 100)})
		w.flush()
	}
	if n := len(bookFiles(t, root)); n != 0 || len(w.waiting) != bookKeep {
		t.Fatalf("%d files, %d wait", n, len(w.waiting))
	}
	w.minFree = 1
	w.flush()
	files := bookFiles(t, root)
	if len(files) != bookKeep || len(w.waiting) != 0 || !slices.Contains(files, bookPath(root, bookT0+(bookKeep+1)*bookPartMs)) {
		t.Fatalf("%d files, %d wait", len(files), len(w.waiting))
	}
}

func TestBookConnectsAgainAfterNonsenseAndSilenceAndKeepsEverything(t *testing.T) {
	root, visits, fourth := t.TempDir(), 0, make(chan struct{})
	up := websocket.Upgrader{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		c, err := up.Upgrade(w, req, nil)
		if err != nil {
			return
		}
		defer c.Close()
		visits++
		n := int64(visits)
		send := func(s string) { c.WriteMessage(websocket.TextMessage, []byte(s)) }
		switch n {
		case 1:
			send(bookMessage("BTCUSDT", bookT0+1000, 100))
			send(`{"error": {"code": 1}}`) // not a book: a new connection, not the end
		case 2:
			send(bookMessage("BTCUSDT", bookT0+299_999, 100)) // and says nothing more, but stays connected
		case 3:
			send(bookMessage("BTCUSDT", bookT0+300_000, 100)) // the next five minutes: a new file
			send(bookMessage("ETHUSDT", bookT0+300_500, 100))
			close(fourth)
		}
		c.ReadMessage()
	}))
	defer srv.Close()
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	r := &bookRecorder{url: "ws" + strings.TrimPrefix(srv.URL, "http"), silent: 300 * time.Millisecond, wait: 10 * time.Millisecond, w: &bookWriter{root: root, minFree: 1}}
	go func() { r.run(ctx); close(done) }()
	select {
	case <-fourth:
	case <-time.After(10 * time.Second):
		t.Fatal("no third connection")
	}
	time.Sleep(100 * time.Millisecond)
	cancel() // stopping writes what is in memory
	<-done
	var got [][]int64
	for _, f := range bookFiles(t, root) {
		rows, err := parquet.ReadFile[bookRow](f)
		if err != nil {
			t.Fatal(err)
		}
		var ts []int64
		for _, x := range rows {
			if !slices.Contains(ts, x.TS) {
				ts = append(ts, x.TS)
			}
		}
		got = append(got, ts)
	}
	if want := [][]int64{{bookT0 + 1000, bookT0 + 299_999}, {bookT0 + 300_000, bookT0 + 300_500}}; !reflect.DeepEqual(got, want) {
		t.Fatalf("%v, want %v", got, want)
	}
}

func TestBookAsksForTwentyLevelsOfTwentySymbols(t *testing.T) {
	s := slices.Compact(slices.Sorted(slices.Values(bookSymbols)))
	if len(s) != 20 || strings.Count(bookURL(), "@depth20@500ms") != 20 || !strings.Contains(bookURL(), "=btcusdt@depth20@500ms/") {
		t.Fatalf("%d symbols, %s", len(s), bookURL())
	}
}
