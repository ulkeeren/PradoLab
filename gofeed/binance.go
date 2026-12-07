package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Port of pradolab/symbols.py and pradolab/record/meta.py: same universe, same thresholds files.

const rest = "https://fapi.binance.com"

var httpClient = &http.Client{Timeout: 15 * time.Second}

func getJSON(path string, v any) (err error) {
	for attempt := 0; attempt < 4; attempt++ {
		if attempt > 0 {
			time.Sleep(time.Second << (attempt - 1))
		}
		var resp *http.Response
		if resp, err = httpClient.Get(rest + path); err != nil {
			continue
		}
		if resp.StatusCode != http.StatusOK {
			err = fmt.Errorf("GET %s: %s", path, resp.Status)
		} else {
			err = json.NewDecoder(resp.Body).Decode(v)
		}
		resp.Body.Close()
		if err == nil {
			return nil
		}
	}
	return err
}

// clockOffsetMs is Binance's clock minus ours; the sample with the smallest round trip wins (RTT/2 least wrong).
func clockOffsetMs(samples int) (float64, error) {
	bestRTT, best := math.Inf(1), 0.0
	for i := 0; i < samples; i++ {
		var r struct {
			ServerTime int64 `json:"serverTime"`
		}
		t0 := time.Now()
		if err := getJSON("/fapi/v1/time", &r); err != nil {
			return 0, err
		}
		t1 := time.Now()
		if rtt := t1.Sub(t0).Seconds(); rtt < bestRTT {
			mid := float64(t0.UnixMicro()+t1.UnixMicro()) / 2000
			bestRTT, best = rtt, float64(r.ServerTime)-mid
		}
	}
	return best, nil
}

type Thresholds struct {
	Tick   float64 `json:"tick"`
	Volume float64 `json:"volume"`
	Dollar float64 `json:"dollar"`
}

// loadUniverse returns live USDT perpetuals, most liquid first, with bar thresholds = 24h totals / barsPerDay.
func loadUniverse(barsPerDay, top int, only []string, tradfi bool) ([]string, map[string]Thresholds, error) {
	var info struct {
		Symbols []struct{ Symbol, ContractType, QuoteAsset, Status string }
	}
	if err := getJSON("/fapi/v1/exchangeInfo", &info); err != nil {
		return nil, nil, err
	}
	live := map[string]bool{}
	for _, s := range info.Symbols {
		ok := s.ContractType == "PERPETUAL" || (tradfi && s.ContractType == "TRADIFI_PERPETUAL")
		if ok && s.QuoteAsset == "USDT" && s.Status == "TRADING" {
			if len(s.Symbol) > 24 { // the WAL row holds 24 bytes
				log.Printf("skipping %q: symbol longer than 24 bytes", s.Symbol)
				continue
			}
			live[s.Symbol] = true
		}
	}

	var tickers []struct {
		Symbol, Volume, QuoteVolume string
		Count                       float64
	}
	if err := getJSON("/fapi/v1/ticker/24hr", &tickers); err != nil {
		return nil, nil, err
	}
	type row struct {
		sym       string
		vol, qvol float64
		count     float64
	}
	var rows []row
	for _, t := range tickers {
		vol, _ := strconv.ParseFloat(t.Volume, 64)
		qvol, _ := strconv.ParseFloat(t.QuoteVolume, 64)
		if live[t.Symbol] && vol > 0 {
			rows = append(rows, row{t.Symbol, vol, qvol, t.Count})
		}
	}
	sort.SliceStable(rows, func(i, j int) bool { return rows[i].qvol > rows[j].qvol })

	if len(only) > 0 {
		wanted := map[string]bool{}
		for _, s := range only {
			wanted[strings.ToUpper(strings.TrimSpace(s))] = true
		}
		kept := rows[:0]
		for _, r := range rows {
			if wanted[r.sym] {
				kept = append(kept, r)
				delete(wanted, r.sym)
			}
		}
		if len(wanted) > 0 {
			return nil, nil, fmt.Errorf("not a live USDT perpetual (or no volume): %v", keys(wanted))
		}
		rows = kept
	} else if top > 0 && top < len(rows) {
		rows = rows[:top]
	}

	order := make([]string, len(rows))
	th := make(map[string]Thresholds, len(rows))
	bpd := float64(barsPerDay)
	for i, r := range rows {
		order[i] = r.sym
		th[r.sym] = Thresholds{Tick: max(r.count/bpd, 10), Volume: r.vol / bpd, Dollar: r.qvol / bpd}
	}
	return order, th, nil
}

func keys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func metaDir(root, exchange string) (string, error) {
	d := filepath.Join(root, "meta", "exchange="+exchange)
	return d, os.MkdirAll(d, 0o755)
}

// saveThresholds writes meta/exchange=<id>/thresholds-<UTC time>.json, which replay and the backtest read.
func saveThresholds(root, exchange string, th map[string]Thresholds) error {
	d, err := metaDir(root, exchange)
	if err != nil {
		return err
	}
	b, err := json.Marshal(th)
	if err != nil {
		return err
	}
	name := "thresholds-" + time.Now().UTC().Format("20060102T150405Z") + ".json"
	return os.WriteFile(filepath.Join(d, name), b, 0o644)
}

func logUniverseChange(root, exchange string, added, removed []string) error {
	d, err := metaDir(root, exchange)
	if err != nil {
		return err
	}
	b, _ := json.Marshal(map[string]any{"ts": time.Now().UnixMilli(), "added": nonNil(added), "removed": nonNil(removed)})
	f, err := os.OpenFile(filepath.Join(d, "universe-changes.jsonl"), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	_, err = f.Write(append(b, '\n'))
	return errors.Join(err, f.Close())
}

func nonNil(s []string) []string {
	if s == nil {
		return []string{}
	}
	return s
}

// planRefresh is pradolab/refresh.py: a symbol counts as removed only after `grace` refreshes in a row without it,
// so one flaky REST answer cannot drop a live symbol.
func planRefresh(tracked, fresh map[string]bool, absent map[string]int, grace int) (added, removed []string, next map[string]int) {
	next = map[string]int{}
	for s, c := range absent {
		if tracked[s] && !fresh[s] {
			next[s] = c + 1
		}
	}
	for s := range tracked {
		if !fresh[s] {
			if _, ok := next[s]; !ok {
				next[s] = 1
			}
		}
	}
	for s := range fresh {
		if !tracked[s] {
			added = append(added, s)
		}
	}
	for s, c := range next {
		if c >= grace {
			removed = append(removed, s)
			delete(next, s)
		}
	}
	sort.Strings(added)
	sort.Strings(removed)
	return added, removed, next
}
