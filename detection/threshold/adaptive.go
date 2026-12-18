package threshold

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strconv"

	"github.com/redis/go-redis/v9"
)

// CardThreshold stores a card's spending statistics for its adaptive threshold.
type CardThreshold struct {
	CardID         string  `json:"card_id"`
	BaseThreshold  float32 `json:"base_threshold"`
	FalsePositives int     `json:"false_positives"`
	TruePositives  int     `json:"true_positives"`
	TxnCount       int64   `json:"txn_count"`
	AvgSpend       float64 `json:"avg_spend"`
	SpendStdDev    float64 `json:"spend_std_dev"`
	SumSquares     float64 `json:"sum_squares"`
}

// Below this many transactions a card uses the global threshold.
const minHistory = 10

type Calculator struct {
	rdb             *redis.Client
	globalThreshold float32
}

func New(rdb *redis.Client) *Calculator {
	return &Calculator{rdb: rdb, globalThreshold: 0.5}
}

// Stats live in a hash (n, mean, m2). The key name changed from the old
// JSON string "threshold:<card>" so the two formats never collide.
func thresholdKey(cardID string) string {
	return fmt.Sprintf("cardstats:%s", cardID)
}

// Adjust is the threshold rule, free of I/O so it can be tested exactly.
// ct must be the card's history *before* this transaction: a transaction
// that is already in the average dilutes its own anomaly.
func Adjust(ct CardThreshold, amount float64, global float32) float32 {
	if ct.TxnCount < minHistory {
		return global
	}
	t := float64(global)
	// Cards that regularly spend a lot get a higher threshold.
	switch {
	case ct.AvgSpend > 500:
		t += 0.1
	case ct.AvgSpend > 200:
		t += 0.05
	}
	// Consistent, modest spenders: unusual amounts are more telling.
	if ct.SpendStdDev < 50 && ct.AvgSpend < 200 {
		t -= 0.1
	}
	// Far above this card's normal: flag more readily.
	if ct.AvgSpend > 0 {
		switch ratio := amount / ct.AvgSpend; {
		case ratio > 5:
			t -= 0.15
		case ratio > 3:
			t -= 0.08
		}
	}
	return float32(math.Max(0.3, math.Min(0.8, t)))
}

// Observe adds one amount to the running mean and standard deviation
// (Welford's algorithm: numerically stable, one pass).
func (ct *CardThreshold) Observe(amount float64) {
	ct.TxnCount++
	delta := amount - ct.AvgSpend
	ct.AvgSpend += delta / float64(ct.TxnCount)
	ct.SumSquares += delta * (amount - ct.AvgSpend)
	if ct.TxnCount > 1 {
		ct.SpendStdDev = math.Sqrt(ct.SumSquares / float64(ct.TxnCount-1))
	}
}

// observeScript applies one Observe step inside Redis. A Lua script runs
// atomically, so concurrent transactions on one card cannot overwrite each
// other's update, in one round trip and with no retries. Same arithmetic as
// CardThreshold.Observe (Welford).
var observeScript = redis.NewScript(`
local n = tonumber(redis.call('HGET', KEYS[1], 'n') or '0') + 1
local mean = tonumber(redis.call('HGET', KEYS[1], 'mean') or '0')
local m2 = tonumber(redis.call('HGET', KEYS[1], 'm2') or '0')
local x = tonumber(ARGV[1])
local delta = x - mean
mean = mean + delta / n
m2 = m2 + delta * (x - mean)
redis.call('HSET', KEYS[1], 'n', n, 'mean', string.format('%.17g', mean), 'm2', string.format('%.17g', m2))
return n
`)

// load reads a card's statistics; a card never seen has none.
func (c *Calculator) load(ctx context.Context, cardID string) (CardThreshold, error) {
	h, err := c.rdb.HGetAll(ctx, thresholdKey(cardID)).Result()
	if err != nil {
		return CardThreshold{}, err
	}
	ct := CardThreshold{CardID: cardID, BaseThreshold: c.globalThreshold}
	if len(h) == 0 {
		return ct, nil
	}
	n, err1 := strconv.ParseInt(h["n"], 10, 64)
	mean, err2 := strconv.ParseFloat(h["mean"], 64)
	m2, err3 := strconv.ParseFloat(h["m2"], 64)
	if err := errors.Join(err1, err2, err3); err != nil {
		return CardThreshold{}, fmt.Errorf("threshold: corrupt stats for %s: %w", cardID, err)
	}
	ct.TxnCount, ct.AvgSpend, ct.SumSquares = n, mean, m2
	if n > 1 {
		ct.SpendStdDev = math.Sqrt(m2 / float64(n-1))
	}
	return ct, nil
}

// GetThreshold returns the card's adaptive threshold for this amount, from
// its history so far. Call it before UpdateStats. On any Redis or decoding
// error it returns the global threshold (fail safe: the score is still
// judged, just without personalisation).
func (c *Calculator) GetThreshold(ctx context.Context, cardID string, amount float64) float32 {
	ct, err := c.load(ctx, cardID)
	if err != nil {
		return c.globalThreshold
	}
	return Adjust(ct, amount, c.globalThreshold)
}

// UpdateStats adds this transaction to the card's statistics, atomically.
func (c *Calculator) UpdateStats(ctx context.Context, cardID string, amount float64) error {
	return observeScript.Run(ctx, c.rdb, []string{thresholdKey(cardID)}, strconv.FormatFloat(amount, 'g', -1, 64)).Err()
}
