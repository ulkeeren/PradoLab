// mockex is the local exchange every engine is benchmarked against (TG-42). It speaks Binance's formats on loopback:
// /stream sends combined-stream bookTicker messages, /ws-api takes order.place requests and answers them. It sends
// one tick, waits for the order that tick triggers, records the time between the two (tick-to-order), checks the
// order's HMAC signature, answers it, and only then sends the next tick, so no message ever queues behind another.
//
//	mockex -n 100000 -warmup 10000 -port 9100 -label go
package main

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/gorilla/websocket"
	"pradolab/engine/clock"
)

// Test credentials, the same in every engine; nothing here is a real key.
const apiKey, secret = "benchkey", "benchsecret"

type order struct {
	ID     string                     `json:"id"`
	Method string                     `json:"method"`
	Params map[string]json.RawMessage `json:"params"`
}

func main() {
	n := flag.Int("n", 100000, "measured ticks")
	warmup := flag.Int("warmup", 10000, "ticks sent before measuring")
	port := flag.Int("port", 9100, "loopback port")
	label := flag.String("label", "", "engine name for the result line")
	timeout := flag.Duration("timeout", 2*time.Second, "give up when an order takes longer than this")
	flag.Parse()

	md, api := make(chan *websocket.Conn, 1), make(chan *websocket.Conn, 1)
	up := websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
	handle := func(ch chan *websocket.Conn) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			c, err := up.Upgrade(w, r, nil)
			if err != nil {
				log.Print(err)
				return
			}
			ch <- c
			select {} // the bench loop owns the connection now
		}
	}
	http.Handle("/stream", handle(md))
	http.Handle("/ws-api", handle(api))
	go func() { log.Fatal(http.ListenAndServe(fmt.Sprintf("127.0.0.1:%d", *port), nil)) }()
	log.Printf("mockex listening on 127.0.0.1:%d, waiting for an engine", *port)
	mc, ac := <-md, <-api
	setNoDelay(mc)
	setNoDelay(ac)

	total := *warmup + *n
	lat := make([]int64, 0, *n) // ns
	buf := make([]byte, 0, 512)
	bad := 0
	// priming tick: the strategy needs a previous mid, so this one triggers no order (tick(-1) is one 0.10 below tick 0)
	if err := mc.WriteMessage(websocket.TextMessage, tick(buf, -1)); err != nil {
		log.Fatal(err)
	}
	for i := 0; i < total; i++ {
		buf = tick(buf[:0], i)
		t0 := time.Now()
		c0 := clock.Now()
		if err := mc.WriteMessage(websocket.TextMessage, buf); err != nil {
			log.Fatalf("tick %d: %v", i, err)
		}
		ac.SetReadDeadline(t0.Add(*timeout))
		_, msg, err := ac.ReadMessage()
		dt := clock.Now() - c0
		if err != nil {
			log.Fatalf("tick %d: no order: %v", i, err)
		}
		if i >= *warmup {
			lat = append(lat, dt)
		}
		var o order
		if err := json.Unmarshal(msg, &o); err != nil || o.Method != "order.place" || !signed(o.Params) {
			bad++
			if bad <= 3 {
				log.Printf("tick %d: bad order %s", i, msg)
			}
		}
		if err := ac.WriteMessage(websocket.TextMessage, ack(o, i)); err != nil {
			log.Fatalf("ack %d: %v", i, err)
		}
	}
	mc.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, "done"))
	ac.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, "done"))
	time.Sleep(200 * time.Millisecond) // let the engine print its own numbers

	slices.Sort(lat)
	q := func(p float64) float64 { return float64(lat[int(p*float64(len(lat)-1))]) / 1e3 }
	res := map[string]any{"label": *label, "n": len(lat), "bad": bad, "p50_us": q(.5), "p90_us": q(.9),
		"p99_us": q(.99), "p999_us": q(.999), "max_us": q(1)}
	out, _ := json.Marshal(res)
	fmt.Println(string(out))
	if bad > 0 {
		os.Exit(1)
	}
}

// tick is the i-th bookTicker. The mid alternates up and down by one tick (0.10), so the engine's strategy (buy when
// the mid rises, sell when it falls) sends an order on every tick.
func tick(b []byte, i int) []byte {
	bid := int64(970000 + i%2) // in 0.10 ticks: 97000.0 / 97000.1
	ask := bid + 1
	now := time.Now().UnixMilli()
	b = append(b, `{"stream":"btcusdt@bookTicker","data":{"e":"bookTicker","u":`...)
	b = strconv.AppendInt(b, int64(i+1), 10)
	b = append(b, `,"s":"BTCUSDT","b":"`...)
	b = appendPx(b, bid)
	b = append(b, `","B":"1.250","a":"`...)
	b = appendPx(b, ask)
	b = append(b, `","A":"0.840","T":`...)
	b = strconv.AppendInt(b, now, 10)
	b = append(b, `,"E":`...)
	b = strconv.AppendInt(b, now, 10)
	return append(b, `}}`...)
}

// appendPx writes a price held in tenths (BTCUSDT's 0.10 tick) as "97000.1".
func appendPx(b []byte, tenths int64) []byte {
	b = strconv.AppendInt(b, tenths/10, 10)
	return append(append(b, '.'), byte('0'+tenths%10))
}

// signed checks the Binance WS API signature: HMAC-SHA256 of the other params, sorted by key, as a query string.
func signed(p map[string]json.RawMessage) bool {
	sig, ok := p["signature"]
	if !ok || string(p["apiKey"]) != `"`+apiKey+`"` {
		return false
	}
	keys := make([]string, 0, len(p))
	for k := range p {
		if k != "signature" {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	var q strings.Builder
	for i, k := range keys {
		if i > 0 {
			q.WriteByte('&')
		}
		q.WriteString(k + "=" + strings.Trim(string(p[k]), `"`))
	}
	m := hmac.New(sha256.New, []byte(secret))
	m.Write([]byte(q.String()))
	return strings.Trim(string(sig), `"`) == hex.EncodeToString(m.Sum(nil))
}

func ack(o order, i int) []byte {
	b, _ := json.Marshal(map[string]any{"id": o.ID, "status": 200, "result": map[string]any{
		"orderId": i + 1, "clientOrderId": strings.Trim(string(o.Params["newClientOrderId"]), `"`), "status": "EXPIRED"}})
	return b
}

func setNoDelay(c *websocket.Conn) {
	if t, ok := c.NetConn().(interface{ SetNoDelay(bool) error }); ok {
		t.SetNoDelay(true)
	}
}
