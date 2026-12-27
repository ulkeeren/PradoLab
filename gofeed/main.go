// gofeed: Binance USDT-M aggTrade listener -> PradoLab WAL. Drop-in replacement for `python -m pradolab --record`:
// same flags, same WAL files, same control directory (stop files, status-<pid>.json), so the supervisor, ctl,
// compaction, replay, backtest and UI work unchanged. Bars are not built here: samplers read the recorded trades.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

func main() {
	if len(os.Args) > 1 && os.Args[1] == "book" {
		bookMain(os.Args[2:])
		return
	}
	if len(os.Args) > 1 && os.Args[1] == "options" {
		optionsMain(os.Args[2:])
		return
	}
	record := flag.String("record", "", "append raw trades to a WAL under DIR (keep it outside OneDrive)")
	exchange := flag.String("exchange-id", "binance_futures", "exchange name used in the recording layout")
	tag := flag.String("writer-tag", "", "WAL file tag, unique per concurrently running recorder")
	symbolsFlag := flag.String("symbols", "", "comma separated, e.g. btcusdt,ethusdt (default: whole universe)")
	top := flag.Int("top", 0, "only the N most liquid symbols (0 = all)")
	tradfi := flag.Bool("tradfi", false, "also include Binance TradFi perps")
	barsPerDay := flag.Int("bars-per-day", 50, "target bars/day/symbol for the saved thresholds")
	perConn := flag.Int("streams-per-conn", 100, "symbols per websocket connection (max 1024); 100 = 8 connections for ~770 symbols, chosen by TG-14 measurements")
	refreshMin := flag.Float64("refresh-min", -1, "re-read the universe every N minutes (default 30 with --record and no --symbols, else off)")
	metricsAddr := flag.String("metrics-addr", "", "serve Prometheus metrics on this loopback or LAN address, e.g. 192.168.1.2:9101 for the Raspberry Pi (default: off)")
	flag.Bool("quiet-bars", true, "accepted for compatibility with the Python CLI; no bars are built here")
	flag.Parse()
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)

	if !validTag(*tag) {
		log.Fatalf("bad --writer-tag %q", *tag)
	}
	if *metricsAddr != "" {
		if err := localOnly(*metricsAddr); err != nil {
			log.Fatal(err)
		}
		metricsOn.Store(true)
		pingEvery = 5 * time.Second // the ping round trip is a metric now
	}
	if *perConn < 1 || *perConn > 1024 {
		log.Fatalf("--streams-per-conn must be 1..1024, got %d", *perConn)
	}
	var only []string
	if *symbolsFlag != "" {
		only = strings.Split(*symbolsFlag, ",")
	}
	order, thresholds, err := loadUniverse(*barsPerDay, *top, only, *tradfi)
	if err != nil {
		log.Fatalf("universe: %v", err)
	}
	log.Printf("universe: %d symbols", len(order))
	if *record != "" {
		if err := saveThresholds(*record, *exchange, thresholds); err != nil {
			log.Fatalf("thresholds: %v", err)
		}
	}

	st := &Stats{}
	refreshClock := func() {
		if off, err := clockOffsetMs(7); err != nil {
			log.Printf("clock offset: %v (keeping %.0fms)", err, st.offset())
		} else {
			st.setOffset(off)
			log.Printf("local clock is %.0fms behind Binance (lag figures are corrected for this)", off)
		}
	}
	refreshClock()

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	started := time.Now()

	trades := make(chan Trade, 1<<17) // ~13 s of a busy market, absorbs a slow fsync
	var written, failed atomic.Int64
	var w *walWriter
	if *record != "" {
		w = newWalWriter(*record, *exchange, *tag)
	}
	recDone := make(chan struct{})
	go func() { recordLoop(w, trades, 5000, time.Second, &written, &failed); close(recDone) }()

	var (
		shardsMu sync.Mutex
		shards   []*Shard
		wg       sync.WaitGroup
		nSymbols atomic.Int64
	)
	// weight is a symbol's 24h trade count (per bar): it tracks the aggTrade msg/s a symbol puts on its connection
	// far better than USD volume, which BTC and ETH dominate.
	addShards := func(syms []string, weight func(string) float64) {
		shardsMu.Lock()
		defer shardsMu.Unlock()
		for _, g := range spread(shards, syms, weight, *perConn) {
			sh := newShard(len(shards), g)
			shards = append(shards, sh)
			wg.Add(1)
			go func() { defer wg.Done(); sh.run(ctx, trades, st) }()
		}
	}
	shardState := func() (total, up int) {
		shardsMu.Lock()
		defer shardsMu.Unlock()
		return connCounts(shards)
	}

	tracked := map[string]bool{}
	for _, s := range order {
		tracked[s] = true
	}
	nSymbols.Store(int64(len(order)))
	addShards(order, func(s string) float64 { return thresholds[s].Tick })

	every := func(d time.Duration, f func()) {
		go func() {
			t := time.NewTicker(d)
			defer t.Stop()
			for {
				select {
				case <-ctx.Done():
					return
				case <-t.C:
					f()
				}
			}
		}()
	}

	every(10*time.Minute, refreshClock) // the PC clock drifts; a stale offset makes lag figures meaningless

	if metricsOn.Load() {
		m := newMetrics()
		list := func() []*Shard { shardsMu.Lock(); defer shardsMu.Unlock(); return slices.Clone(shards) }
		every(5*time.Second, func() { m.tick(list(), st.msgs.Load()) })
		go serveMetrics(ctx, *metricsAddr, m, feedState{st: st, written: &written, failed: &failed,
			queue: func() int { return len(trades) }, symbols: &nSymbols, shards: list})
	}

	lastMsgs, lastT, lastShard := int64(0), time.Now(), map[*Shard]int64{}
	every(10*time.Second, func() {
		now, msgs := time.Now(), st.msgs.Load()
		dt := now.Sub(lastT).Seconds()
		rate := float64(msgs-lastMsgs) / dt
		lastMsgs, lastT = msgs, now
		shardsMu.Lock()
		list := slices.Clone(shards)
		shardsMu.Unlock()
		var lag []float64
		per := make([]string, len(list)) // msg/s and p99 lag of each connection: the one falling behind stands out
		for i, sh := range list {
			l := sh.drainLag()
			slices.Sort(l)
			m := sh.msgs.Load()
			per[i] = fmt.Sprintf("%.0f/%.0f", float64(m-lastShard[sh])/dt, pct(l, 0.99))
			lastShard[sh] = m
			lag = append(lag, l...)
		}
		slices.Sort(lag)
		total, up := shardState()
		log.Printf("%.0f msg/s | feed lag p50=%.0fms p99=%.0fms | queue=%d | recorded=%d failed=%d gaps=%d reconnects=%d bad=%d | shards %d/%d | msg/s/p99ms per shard: %s",
			rate, pct(lag, 0.5), pct(lag, 0.99), len(trades), written.Load(), failed.Load(), st.gaps.Load(), st.reconnects.Load(), st.badMsgs.Load(), up, total, strings.Join(per, " "))
	})

	var ctl *control
	if *record != "" {
		if ctl, err = newControl(*record, started); err != nil {
			log.Fatalf("control dir: %v", err)
		}
		every(time.Second, func() {
			if ctl.stopRequested() {
				log.Printf("stop requested through the control directory")
				cancel()
			}
		})
		writeStatus := func() {
			total, up := shardState()
			err := ctl.writeStatus(map[string]any{
				"tag": *tag, "symbols": nSymbols.Load(), "shards_total": total, "shards_connected": up,
				"msgs": st.msgs.Load(), "recorded": written.Load(), "reconnects": st.reconnects.Load(),
				"bad_msgs": st.badMsgs.Load(), "gaps": st.gaps.Load(),
			})
			if err != nil {
				log.Printf("status: %v", err)
			}
		}
		writeStatus()
		every(5*time.Second, writeStatus)
	}

	refresh := *refreshMin
	if refresh < 0 {
		refresh = 0
		if *record != "" && *symbolsFlag == "" {
			refresh = 30
		}
	}
	if refresh > 0 && *symbolsFlag == "" {
		absent := map[string]int{}
		every(time.Duration(refresh*float64(time.Minute)), func() {
			freshOrder, fresh, err := loadUniverse(*barsPerDay, *top, nil, *tradfi)
			if err != nil {
				log.Printf("universe refresh failed: %v", err)
				return
			}
			freshSet := map[string]bool{}
			for _, s := range freshOrder {
				freshSet[s] = true
			}
			var added, removed []string
			added, removed, absent = planRefresh(tracked, freshSet, absent, 2)
			if len(added)+len(removed) == 0 {
				log.Printf("universe refresh: no change (%d symbols)", len(tracked))
				return
			}
			for _, s := range added {
				thresholds[s] = fresh[s]
				tracked[s] = true
			}
			if len(added) > 0 {
				addShards(added, func(s string) float64 { return fresh[s].Tick })
			}
			if len(removed) > 0 {
				gone := map[string]bool{}
				for _, s := range removed {
					gone[s] = true
					delete(tracked, s)
				}
				shardsMu.Lock()
				for _, sh := range shards {
					sh.drop(gone)
				}
				shardsMu.Unlock()
			}
			nSymbols.Store(int64(len(tracked)))
			log.Printf("universe refresh: +%d %v, -%d %v", len(added), head(added), len(removed), head(removed))
			if *record != "" {
				if err := errors.Join(saveThresholds(*record, *exchange, thresholds), logUniverseChange(*record, *exchange, added, removed)); err != nil {
					log.Printf("meta: %v", err)
				}
			}
		})
	}
	total, _ := shardState()
	log.Printf("%d websocket connection(s), universe refresh every %g min (0 = off)", total, refresh)

	<-ctx.Done()
	log.Printf("shutting down: closing connections, flushing the WAL")
	wg.Wait() // shards gone: nothing sends on trades any more
	close(trades)
	<-recDone
	log.Printf("recorded %d trades (%d lost)", written.Load(), failed.Load())
	if ctl != nil {
		ctl.clearStatus()
	}
}

func head(s []string) []string { return s[:min(len(s), 10)] }

func pct(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	return sorted[int(float64(len(sorted)-1)*q)]
}

func validTag(t string) bool {
	for _, r := range t {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '_' || r == '-') {
			return false
		}
	}
	return true
}

// control is pradolab/control.py: stop files and the status heartbeat the supervisor and `pradolab.ctl` read.
type control struct {
	dir     string
	pid     int
	started time.Time
}

func newControl(root string, started time.Time) (*control, error) {
	d := filepath.Join(root, "control")
	return &control{dir: d, pid: os.Getpid(), started: started}, os.MkdirAll(d, 0o755)
}

func (c *control) stopRequested() bool {
	newer := func(name string) bool { // 1 s tolerance for coarse filesystem timestamps
		fi, err := os.Stat(filepath.Join(c.dir, name))
		return err == nil && fi.ModTime().After(c.started.Add(-time.Second))
	}
	return newer("stop") || newer(fmt.Sprintf("stop-%d", c.pid))
}

func (c *control) statusPath() string {
	return filepath.Join(c.dir, fmt.Sprintf("status-%d.json", c.pid))
}

func (c *control) writeStatus(status map[string]any) error {
	status["pid"] = c.pid
	status["started"] = float64(c.started.UnixMicro()) / 1e6
	status["updated"] = float64(time.Now().UnixMicro()) / 1e6
	b, err := json.Marshal(status)
	if err != nil {
		return err
	}
	tmp := c.statusPath() + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	_, err = f.Write(b)
	if err == nil {
		err = f.Sync() // without it a power cut can leave the renamed file full of zero bytes
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	return os.Rename(tmp, c.statusPath())
}

func (c *control) clearStatus() { os.Remove(c.statusPath()) }
