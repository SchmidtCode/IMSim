# Unreleased

## Changed

- Planning now uses 28 days per month, matching Infor CSD, for OP, LP, safety stock, critical
  point, days of supply and ASQ (#101). Simulated demand and the ASQ period follow it.
- LP rounds the review cycle to hundredths of a month, as CSD does.
- Order quantity is EOQ capped at a year of usage. A long review cycle no longer raises it.
- Lesson usage rates are about 7% lower so items still sell at the same daily pace.
- Lesson 18 uses the default R-Cost and a new near-line item, so the 11-day bridge still
  decides whether the buy clears its $7,500 target.
- Changing Days per month in Global Parameters now recalculates OP as well.

## Removed

- The separate days-per-month settings for daily usage, lead time, review cycle and ASQ.

## Upgrading

- Sessions saved before this release keep 30 days per month. Restart the lesson, reset the
  session, or set Days per month to 28 in Global Parameters.
