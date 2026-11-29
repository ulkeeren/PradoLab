// One compressed websocket connection to high-volume Binance streams: how much can one connection carry?
// Prints msg/s, decompressed Mbit/s and feed lag (local receive - exchange event time, raw: includes clock offset).
// A connection that falls behind shows a growing lag before Binance drops it.
//
// Build: cd stress\burst; $env:GOTOOLCHAIN='local'; go build -o burst.exe .
// Scripts (TG-14): run.ps1 = one connection carrying N symbols' depth streams, NIC Mbit/s per second;
// load.ps1 = steady connection (url.txt from run.ps1) with a 9 s bulk download in the middle, plus ping;
// spikes.ps1 = who fills the line (connections seen during > 20 Mbit/s seconds).
package main

import (
	"encoding/json"
	"flag"
	"log"
	"net/http"
	"os"
	"slices"
	"time"

	"github.com/gorilla/websocket"
)

func main() {
	urlFile := flag.String("urlfile", "", "file holding the websocket url")
	dur := flag.Duration("for", time.Minute, "how long to read")
	nocomp := flag.Bool("nocomp", false, "do not ask for permessage-deflate")
	flag.Parse()
	url, err := os.ReadFile(*urlFile)
	if err != nil {
		log.Fatal(err)
	}
	d := websocket.Dialer{HandshakeTimeout: 15 * time.Second, Proxy: http.ProxyFromEnvironment, ReadBufferSize: 64 << 10,
		EnableCompression: !*nocomp}
	c, resp, err := d.Dial(string(url), nil)
	if err != nil {
		if resp != nil {
			log.Fatalf("%v: HTTP %s", err, resp.Status)
		}
		log.Fatal(err)
	}
	defer c.Close()
	log.Printf("connected, compression %q", resp.Header.Get("Sec-WebSocket-Extensions"))
	start := time.Now()
	c.SetReadDeadline(start.Add(*dur))
	var n, b, wn, wb int64
	var lag []float64
	win := start
	for {
		_, msg, err := c.ReadMessage()
		if err != nil {
			log.Printf("stopped after %.0f s: %v", time.Since(start).Seconds(), err)
			break
		}
		now := float64(time.Now().UnixMicro()) / 1000
		var m struct {
			Data struct {
				Ev string `json:"e"` // must be declared: Go matches keys case-insensitively, "e" would land in E
				E  int64  `json:"E"`
			} `json:"data"`
		}
		if json.Unmarshal(msg, &m) == nil && m.Data.E > 0 {
			lag = append(lag, now-float64(m.Data.E))
		}
		n, b, wn, wb = n+1, b+int64(len(msg)), wn+1, wb+int64(len(msg))
		if s := time.Since(win).Seconds(); s >= 3 && len(lag) > 0 {
			slices.Sort(lag)
			p := func(q float64) float64 { return lag[int(q*float64(len(lag)-1))] }
			log.Printf("%6.0f msg/s  %5.1f Mbit/s decompressed  lag p50=%.0fms max=%.0fms", float64(wn)/s,
				float64(wb)*8/1e6/s, p(0.5), p(1))
			wn, wb, lag, win = 0, 0, lag[:0], time.Now()
		}
	}
	s := time.Since(start).Seconds()
	log.Printf("total %d msgs, %.0f msg/s, %.1f Mbit/s decompressed, %.0f bytes/msg", n, float64(n)/s,
		float64(b)*8/1e6/s, float64(b)/float64(max(n, 1)))
}
