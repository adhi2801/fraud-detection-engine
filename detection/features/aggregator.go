package features

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	"fraud-engine/shared"

	"github.com/redis/go-redis/v9"
)

const windowDuration = time.Hour

// Aggregator keeps a one-hour sliding window of transactions per card in a
// Redis sorted set (score = event time in ms) and turns it into features.
//
// The window is anchored on the transaction's own timestamp, not the wall
// clock, and only reads what happened up to that moment. So replaying or
// backfilling a stream produces the features the card had at the time
// (point-in-time correct), and the count, spend and merchant features are all
// computed from the same pruned window.
type Aggregator struct {
	rdb *redis.Client
	now func() time.Time
}

func New(rdb *redis.Client) *Aggregator {
	return &Aggregator{rdb: rdb, now: time.Now}
}

// eventTime is the transaction's timestamp, or the clock when it has none.
func (a *Aggregator) eventTime(tx shared.Transaction) time.Time {
	if tx.Timestamp.IsZero() {
		return a.now()
	}
	return tx.Timestamp
}

func (a *Aggregator) Aggregate(ctx context.Context, tx shared.Transaction) (shared.Features, error) {
	at := a.eventTime(tx).UnixMilli()
	windowStart := at - windowDuration.Milliseconds()
	key := fmt.Sprintf("card:%s:txns", tx.CardID)
	member := fmt.Sprintf("%s:%.2f:%s", tx.ID, tx.AmountUSD, tx.MerchantID)

	pipe := a.rdb.Pipeline()
	pipe.ZAdd(ctx, key, redis.Z{Score: float64(at), Member: member})
	// Drop what has left the window, so the set cannot grow without bound
	// for a busy card (Expire alone never fires while the card stays active).
	pipe.ZRemRangeByScore(ctx, key, "-inf", "("+strconv.FormatInt(windowStart, 10))
	pipe.Expire(ctx, key, windowDuration+time.Minute)
	// (windowStart, at]: the last hour up to and including this transaction,
	// nothing after it even when events arrive out of order.
	rangeCmd := pipe.ZRangeByScore(ctx, key, &redis.ZRangeBy{
		Min: "(" + strconv.FormatInt(windowStart, 10),
		Max: strconv.FormatInt(at, 10),
	})
	if _, err := pipe.Exec(ctx); err != nil {
		return shared.Features{}, fmt.Errorf("redis pipeline: %w", err)
	}

	f := windowFeatures(rangeCmd.Val())
	f.AmountUSD = float32(tx.AmountUSD)
	if tx.CountryCode != "US" {
		f.IsInternational = 1
	}
	return f, nil
}

// windowFeatures summarises window members of the form "id:amount:merchant".
// The merchant is the last field and may itself contain ':'; a malformed
// member still counts as a transaction but adds no spend or merchant.
func windowFeatures(members []string) shared.Features {
	var spend float64
	merchants := map[string]struct{}{}
	for _, m := range members {
		parts := strings.SplitN(m, ":", 3)
		if len(parts) != 3 {
			continue
		}
		if amt, err := strconv.ParseFloat(parts[1], 64); err == nil {
			spend += amt
		}
		merchants[parts[2]] = struct{}{}
	}
	return shared.Features{
		TxnCount1h:      float32(len(members)),
		TotalSpend1h:    float32(spend),
		DistinctMerch1h: float32(len(merchants)),
	}
}
