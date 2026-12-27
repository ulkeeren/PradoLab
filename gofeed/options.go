package main

// tgfeed options --root E:\tgdata [--log-file E:\tgdata\logs\options.log]
//
// Records all options on Binance every five minutes, day and night (TG-99): Binance gives no history of them. A process of its
// own, like the order books: the trade recorder does not know about it.
//
// Layout: ROOT/options/exchange=binance_options/date=YYYY-MM-DD/part-<ts>.parquet, a file per snapshot, one row per option,
// sorted by symbol. A symbol is underlying-expiry-strike-side, BTC-270129-50000-C; it expires at 08:00 UTC.
//
// - bid and ask 0: nobody quotes that side; its bid_iv or ask_iv is then below 0. Fill at these two, never at the mark price.
// - index is the price of the underlying; in the last hour before an expiry Binance gives the settlement estimate instead.
// - volume and trades are those of the last 24 hours, last is the last trade's price, 0 when there was none.
// - Measured on 2026-12-27: 1,568 options, two requests and 50 of the 400 weight points a minute, 90 KB a snapshot, 9 GB a year.

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/parquet-go/parquet-go"
)

const (
	optionsBase = "https://eapi.binance.com/eapi/v1/"
	optionsFree = 20 << 30 // below this the disk belongs to the trade recorder
	optionsKeep = 288      // snapshots held in memory while the disk refuses them: a day, 60 MB
)

// optionNum is a number that Binance sends as text; what is none becomes NaN, so that one odd field does not cost the snapshot.
type optionNum float64

func (n *optionNum) UnmarshalJSON(b []byte) error {
	v, err := strconv.ParseFloat(strings.Trim(string(b), `"`), 64)
	if err != nil {
		v = math.NaN()
	}
	*n = optionNum(v)
	return nil
}

type optionTicker struct {
	Symbol string    `json:"symbol"`
	Bid    optionNum `json:"bidPrice"`
	Ask    optionNum `json:"askPrice"`
	Last   optionNum `json:"lastPrice"`
	Volume optionNum `json:"volume"`
	Trades int32     `json:"tradeCount"`
	Index  optionNum `json:"exercisePrice"`
}

type optionMark struct {
	Symbol string    `json:"symbol"`
	Mark   optionNum `json:"markPrice"`
	BidIV  optionNum `json:"bidIV"`
	AskIV  optionNum `json:"askIV"`
	MarkIV optionNum `json:"markIV"`
	Delta  optionNum `json:"delta"`
	Gamma  optionNum `json:"gamma"`
	Theta  optionNum `json:"theta"`
	Vega   optionNum `json:"vega"`
	Rate   optionNum `json:"riskFreeInterest"`
}

type optionRow struct {
	Symbol string  `parquet:"symbol,delta,zstd"`
	TS     int64   `parquet:"ts,dict,zstd"` // Binance's clock when it answered, whole seconds, UTC ms
	Bid    float64 `parquet:"bid,dict,zstd"`
	Ask    float64 `parquet:"ask,dict,zstd"`
	Mark   float64 `parquet:"mark,zstd"`
	Index  float64 `parquet:"index,dict,zstd"`
	BidIV  float32 `parquet:"bid_iv,zstd"`
	AskIV  float32 `parquet:"ask_iv,zstd"`
	MarkIV float64 `parquet:"mark_iv,dict,zstd"`
	Delta  float32 `parquet:"delta,zstd"`
	Gamma  float32 `parquet:"gamma,zstd"`
	Theta  float32 `parquet:"theta,zstd"`
	Vega   float32 `parquet:"vega,zstd"`
	Rate   float64 `parquet:"rate,dict,zstd"`
	Last   float64 `parquet:"last,dict,zstd"`
	Volume float64 `parquet:"volume,dict,zstd"`
	Trades int32   `parquet:"trades,dict,zstd"`
}

type optionRecorder struct {
	base, root  string
	every, wait time.Duration // wait: before the second try of a snapshot, then twice as long each time
	tries       int
	minFree     uint64
	waiting     [][]optionRow
}

func (r *optionRecorder) get(ctx context.Context, name string, v any) (time.Time, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, r.base+name, nil)
	if err != nil {
		return time.Time{}, err
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return time.Time{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return time.Time{}, fmt.Errorf("%s: %s", name, resp.Status)
	}
	at, err := http.ParseTime(resp.Header.Get("Date"))
	return at, errors.Join(err, json.NewDecoder(resp.Body).Decode(v))
}

func (r *optionRecorder) snapshot(ctx context.Context) ([]optionRow, error) {
	var tickers []optionTicker
	var marks []optionMark
	at, err := r.get(ctx, "ticker", &tickers)
	if err == nil {
		_, err = r.get(ctx, "mark", &marks)
	}
	if err != nil {
		return nil, err
	}
	quotes := make(map[string]optionTicker, len(tickers))
	for _, t := range tickers {
		quotes[t.Symbol] = t
	}
	rows := make([]optionRow, 0, len(marks))
	for _, m := range marks {
		if t, ok := quotes[m.Symbol]; ok { // else it was listed or expired between the two requests
			rows = append(rows, optionRow{m.Symbol, at.UnixMilli(), float64(t.Bid), float64(t.Ask), float64(m.Mark), float64(t.Index), float32(m.BidIV), float32(m.AskIV),
				float64(m.MarkIV), float32(m.Delta), float32(m.Gamma), float32(m.Theta), float32(m.Vega), float64(m.Rate), float64(t.Last), float64(t.Volume), t.Trades})
		}
	}
	if len(rows) == 0 || len(rows) < max(len(marks), len(tickers))/2 {
		return nil, fmt.Errorf("%d marks and %d tickers have %d options in common", len(marks), len(tickers), len(rows))
	}
	slices.SortFunc(rows, func(a, b optionRow) int { return cmp.Compare(a.Symbol, b.Symbol) })
	return rows, nil
}

// again asks up to r.tries times: about one request in ten breaks off on this line.
func (r *optionRecorder) again(ctx context.Context) (rows []optionRow, err error) {
	for try := range r.tries {
		if try > 0 && !sleep(ctx, r.wait<<(try-1)) {
			return nil, ctx.Err()
		}
		if rows, err = r.snapshot(ctx); err == nil {
			return rows, nil
		}
	}
	return nil, err
}

func sleep(ctx context.Context, d time.Duration) bool {
	select {
	case <-ctx.Done():
		return false
	case <-time.After(d):
		return true
	}
}

// writeOptions stores one snapshot. It is there whole or not at all.
func writeOptions(root string, rows []optionRow, minFree uint64) (string, int64, error) {
	if free, err := freeBytes(root); err != nil || free < minFree {
		return "", 0, errors.Join(err, fmt.Errorf("%.1f GB free on %s", float64(free)/(1<<30), root))
	}
	at := time.UnixMilli(rows[0].TS).UTC()
	path := filepath.Join(root, "options", "exchange=binance_options", at.Format("date=2006-01-02"), fmt.Sprintf("part-%d.parquet", rows[0].TS))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return "", 0, err
	}
	f, err := os.Create(path + ".tmp")
	if err != nil {
		return "", 0, err
	}
	err = errors.Join(parquet.Write(f, rows), f.Sync())
	size, _ := f.Seek(0, io.SeekEnd)
	if err = errors.Join(err, f.Close()); err == nil {
		err = os.Rename(path+".tmp", path)
	}
	return path, size, err
}

// flush writes what waits, oldest first, and says how many of the day's snapshots are there.
func (r *optionRecorder) flush() {
	for len(r.waiting) > 0 {
		rows := r.waiting[0]
		path, size, err := writeOptions(r.root, rows, r.minFree)
		if err != nil {
			log.Printf("not written, %d snapshots wait: %v", len(r.waiting), err)
			if len(r.waiting) > optionsKeep {
				log.Printf("lost: the snapshot of %d", r.waiting[0][0].TS)
				r.waiting = r.waiting[1:]
			}
			return
		}
		r.waiting = r.waiting[1:]
		files, _ := filepath.Glob(filepath.Join(filepath.Dir(path), "part-*.parquet"))
		log.Printf("%s: %d options, %d KB; %d of the %d snapshots of this day so far", filepath.Base(path), len(rows), size/1024, len(files),
			rows[0].TS%86_400_000/r.every.Milliseconds()+1)
	}
}

// run takes a snapshot at every full five minutes until ctx ends.
func (r *optionRecorder) run(ctx context.Context) {
	for sleep(ctx, time.Until(time.Now().Truncate(r.every).Add(r.every))) {
		rows, err := r.again(ctx)
		if ctx.Err() != nil {
			return
		}
		if err != nil {
			log.Printf("missed: %v", err)
			continue
		}
		r.waiting = append(r.waiting, rows)
		r.flush()
	}
}

func optionsMain(args []string) {
	fs := flag.NewFlagSet("tgfeed options", flag.ExitOnError)
	root := fs.String("root", "", "data directory, e.g. E:\\tgdata")
	every := fs.Duration("every", 5*time.Minute, "time between two snapshots")
	logFile := fs.String("log-file", "", "log here instead of the console")
	withParent := fs.Bool("with-parent", false, "end when the program that started this one ends (its end of our standard input closes)")
	fs.Parse(args)
	if *root == "" || *every < 10*time.Second {
		log.Fatal("--root is needed, and --every of at least 10s")
	}
	log.SetFlags(log.LstdFlags)
	if *logFile != "" { // shortcut: not rotated, 12 MB a year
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
	log.Printf("started, a snapshot every %v", *every)
	(&optionRecorder{base: optionsBase, root: *root, every: *every, wait: 2 * time.Second, tries: 6, minFree: optionsFree}).run(ctx)
	log.Printf("stopped")
}
