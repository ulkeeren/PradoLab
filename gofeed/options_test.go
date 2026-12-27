package main

import (
	"context"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/parquet-go/parquet-go"
)

const (
	optionTickers = `[{"symbol":"ETH-270129-1600-P","bidPrice":"0","askPrice":"90.2","lastPrice":"0","volume":"0","tradeCount":0,"exercisePrice":"1596.5"},
		{"symbol":"BTC-270129-50000-C","priceChange":"-3","bidPrice":"3570.000","askPrice":"3590.000","lastPrice":"3580","volume":"12.5","tradeCount":7,"exercisePrice":"49957.1"},
		{"symbol":"BTC-270101-1-C","bidPrice":"1","askPrice":"2","lastPrice":"0","volume":"0","tradeCount":0,"exercisePrice":"49957.1"}]`
	optionMarks = `[{"symbol":"ETH-270129-1600-P","markPrice":"88.1","bidIV":"-1","askIV":"0.71","markIV":"","delta":"-0.48","theta":"-1.9","gamma":"0.002","vega":"1.9","riskFreeInterest":"0"},
		{"symbol":"BTC-270129-50000-C","markPrice":"3571","bidIV":"0.5889","askIV":"0.5921","markIV":"0.589","delta":"0.541","theta":"-53.6","gamma":"0.00004497","vega":"59.3","riskFreeInterest":"0.0281"}]`
)

// optionServer answers like Binance; fail says which requests, counted from 1, break.
func optionServer(t *testing.T, fail func(n int32) bool) *httptest.Server {
	var n atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if k := n.Add(1); fail(k) {
			if k%2 == 0 {
				panic(http.ErrAbortHandler) // the connection breaks off
			}
			http.Error(w, "busy", http.StatusTooManyRequests)
			return
		}
		w.Header().Set("Date", "Sun, 27 Dec 2026 16:30:00 GMT")
		w.Write([]byte(map[string]string{"/ticker": optionTickers, "/mark": optionMarks}[req.URL.Path]))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func optionTestRecorder(t *testing.T, fail func(int32) bool) *optionRecorder {
	return &optionRecorder{base: optionServer(t, fail).URL + "/", root: t.TempDir(), every: 5 * time.Minute, wait: time.Millisecond, tries: 6, minFree: 1}
}

func TestOptionsOneRowPerOptionAfterBrokenRequests(t *testing.T) {
	r := optionTestRecorder(t, func(n int32) bool { return n <= 2 || n == 4 }) // both kinds of failure, and one between the two requests
	rows, err := r.again(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	r.waiting = append(r.waiting, rows)
	r.flush()
	const ts = 1_798_389_000_000 // 2026-12-27 16:30 UTC, the server's clock
	got, err := parquet.ReadFile[optionRow](filepath.Join(r.root, "options", "exchange=binance_options", "date=2026-12-27", "part-1798389000000.parquet"))
	if err != nil || len(got) != 2 || len(r.waiting) != 0 { // the third ticker has no mark price
		t.Fatalf("%v %v", got, err)
	}
	if want := (optionRow{"BTC-270129-50000-C", ts, 3570, 3590, 3571, 49957.1, 0.5889, 0.5921, 0.589, 0.541, 0.00004497, -53.6, 59.3, 0.0281, 3580, 12.5, 7}); got[0] != want {
		t.Fatalf("%v\n%v", got[0], want)
	}
	if e := got[1]; e.Symbol != "ETH-270129-1600-P" || e.Bid != 0 || e.BidIV != -1 || !math.IsNaN(e.MarkIV) {
		t.Fatalf("%v", e)
	}
}

func TestOptionsGivesUpOnASnapshotButNotOnTheRest(t *testing.T) {
	r := optionTestRecorder(t, func(n int32) bool { return n <= 6 })
	if rows, err := r.again(context.Background()); err == nil {
		t.Fatalf("%v", rows)
	}
	if rows, err := r.again(context.Background()); err != nil || len(rows) != 2 {
		t.Fatalf("%v %v", rows, err)
	}
	r.base = optionServer(t, func(int32) bool { return false }).URL + "/nothing/" // an empty answer is no snapshot
	if _, err := r.snapshot(context.Background()); err == nil {
		t.Fatal("no error")
	}
}

func TestOptionsWhatTheDiskRefusesIsWrittenLaterAndTheOldestGoes(t *testing.T) {
	r := &optionRecorder{root: t.TempDir(), every: 5 * time.Minute, minFree: 1 << 60} // a full disk
	for k := range int64(optionsKeep + 2) {
		r.waiting = append(r.waiting, []optionRow{{Symbol: "BTC-270129-50000-C", TS: bookT0 + k*300_000}})
		r.flush()
	}
	if n := len(bookFiles(t, r.root)); n != 0 || len(r.waiting) != optionsKeep || r.waiting[0][0].TS != bookT0+600_000 {
		t.Fatalf("%d files, %d wait", n, len(r.waiting))
	}
	r.minFree = 1
	r.flush()
	if n := len(bookFiles(t, r.root)); n != optionsKeep || len(r.waiting) != 0 {
		t.Fatalf("%d files, %d wait", n, len(r.waiting))
	}
}

func TestOptionsRunTakesASnapshotEachTimeAndEnds(t *testing.T) {
	r := optionTestRecorder(t, func(int32) bool { return false })
	r.every = 50 * time.Millisecond
	ctx, cancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
	defer cancel()
	r.run(ctx)                    // returns
	files := bookFiles(t, r.root) // the server's clock stands still: always the same file
	if len(files) != 1 || !strings.HasSuffix(files[0], ".parquet") {
		t.Fatalf("%v", files)
	}
}
