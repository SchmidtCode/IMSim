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
- Usage conversions go through one `UsageRate` class that stores units per day (#103). Monthly
  usage is still what sessions save.
- Usage per month is called "Monthly Usage" in the Add Item form, the upload headers and the example
  files, which now share the same headers. Files with the earlier headers still import.

## Fixed

- `examples/Example.xlsx` imports. Its usage header was not recognized before.
- An item exactly on its LP is ordered, and orders no longer gain an extra unit or pack from
  floating-point error. In lesson 11, one item becomes due a day earlier.

## Removed

- The separate days-per-month settings for daily usage, lead time, review cycle and ASQ.

## Upgrading

- Saved sessions keep their usage and days per month. Going back to an earlier version afterward
  doesn't: it reads usage as zero from sessions saved by this release.
- Sessions saved before this release keep 30 days per month. Restart the lesson, reset the
  session, or set Days per month to 28 in Global Parameters.
