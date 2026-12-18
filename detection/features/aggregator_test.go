package features

import (
	"context"
	"testing"
	"time"

	"fraud-engine/shared"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
)

func newAgg(t *testing.T) (*Aggregator, *miniredis.Miniredis) {
	t.Helper()
	mr := miniredis.RunT(t)
	return New(redis.NewClient(&redis.Options{Addr: mr.Addr()})), mr
}

var t0 = time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)

func tx(id string, at time.Time, amount float64, merchant string) shared.Transaction {
	return shared.Transaction{ID: id, CardID: "c1", MerchantID: merchant, AmountUSD: amount, CountryCode: "US", Timestamp: at}
}

func TestWindowCountsOnlyTheLastHour(t *testing.T) {
	a, _ := newAgg(t)
	ctx := context.Background()
	// Two transactions 90 and 61 minutes earlier, then two inside the hour.
	for _, x := range []shared.Transaction{
		tx("a", t0.Add(-90*time.Minute), 100, "m1"),
		tx("b", t0.Add(-61*time.Minute), 100, "m2"),
		tx("c", t0.Add(-30*time.Minute), 20, "m3"),
	} {
		if _, err := a.Aggregate(ctx, x); err != nil {
			t.Fatal(err)
		}
	}
	f, err := a.Aggregate(ctx, tx("d", t0, 5, "m3"))
	if err != nil {
		t.Fatal(err)
	}
	// Before the fix, the count used ZCARD on the whole set and said 4 while
	// the spend said 25: the two features disagreed about what "1h" meant.
	if f.TxnCount1h != 2 || f.TotalSpend1h != 25 || f.DistinctMerch1h != 1 {
		t.Fatalf("got count %v spend %v merchants %v, want 2, 25, 1", f.TxnCount1h, f.TotalSpend1h, f.DistinctMerch1h)
	}
}

func TestOldEntriesArePrunedForABusyCard(t *testing.T) {
	a, mr := newAgg(t)
	ctx := context.Background()
	for i := 0; i < 50; i++ { // one transaction every 10 minutes for 8 hours
		if _, err := a.Aggregate(ctx, tx(string(rune('A'+i)), t0.Add(time.Duration(i)*10*time.Minute), 1, "m")); err != nil {
			t.Fatal(err)
		}
	}
	members, err := mr.ZMembers("card:c1:txns")
	if err != nil {
		t.Fatal(err)
	}
	// Only the last hour stays stored: 7 events (0, 10, ..., 60 minutes back).
	if len(members) > 7 {
		t.Fatalf("set holds %d members; old entries are not pruned", len(members))
	}
}

func TestReplayIsPointInTime(t *testing.T) {
	a, _ := newAgg(t)
	ctx := context.Background()
	// A later event arrives first (out of order). The earlier one must not
	// see it: features are what the card looked like at that moment.
	if _, err := a.Aggregate(ctx, tx("late", t0.Add(10*time.Minute), 500, "m9")); err != nil {
		t.Fatal(err)
	}
	f, err := a.Aggregate(ctx, tx("early", t0, 10, "m1"))
	if err != nil {
		t.Fatal(err)
	}
	if f.TxnCount1h != 1 || f.TotalSpend1h != 10 {
		t.Fatalf("earlier event saw the future: count %v spend %v", f.TxnCount1h, f.TotalSpend1h)
	}
}

func TestEventTimeNotWallClock(t *testing.T) {
	a, _ := newAgg(t)
	a.now = func() time.Time { return t0.Add(48 * time.Hour) } // replaying two-day-old data
	ctx := context.Background()
	if _, err := a.Aggregate(ctx, tx("a", t0.Add(-5*time.Minute), 30, "m1")); err != nil {
		t.Fatal(err)
	}
	f, err := a.Aggregate(ctx, tx("b", t0, 70, "m2"))
	if err != nil {
		t.Fatal(err)
	}
	if f.TxnCount1h != 2 || f.TotalSpend1h != 100 {
		t.Fatalf("window used the wall clock: count %v spend %v", f.TxnCount1h, f.TotalSpend1h)
	}
}

func TestInternationalFlagAndMalformedMembers(t *testing.T) {
	a, _ := newAgg(t)
	x := tx("a", t0, 12.5, "m:with:colons")
	x.CountryCode = "IN"
	f, err := a.Aggregate(context.Background(), x)
	if err != nil {
		t.Fatal(err)
	}
	if f.IsInternational != 1 || f.AmountUSD != 12.5 || f.DistinctMerch1h != 1 {
		t.Fatalf("got %+v", f)
	}
	g := windowFeatures([]string{"broken", "x:7:m"})
	if g.TxnCount1h != 2 || g.TotalSpend1h != 7 || g.DistinctMerch1h != 1 {
		t.Fatalf("malformed member handling: %+v", g)
	}
}
