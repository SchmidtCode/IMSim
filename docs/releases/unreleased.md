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
- Every lesson lists its items once, in an Inventory card. The Lesson Snapshot no longer repeats that
  table, and lesson 2's Goal Check is gone because Objectives already shows it (#108).
- Lesson 1 uses the same layout as the other lessons, with a collapsible Lesson Snapshot below the
  chart and Inventory (#110).
- In phone landscape, lessons show one compact Inventory table with a title instead of two (#108).
- On phones, the Lesson Snapshot title is smaller than the titles around it and stays on one line
  (#109).
- ASQ works more like CSD (#117). It averages up to six months of sales instead of one, and Min Hits
  counts hits across those months.
- Month-end, Apply ASQ Now and settings changes start from the raw order point, then use ASQ only if
  it is higher and within the limits. An order point that ASQ raised can now come back down.
- Apply ASQ Now includes the current month so far and no longer starts a new month.
- The certification lesson and the simulator show Raw OP next to OP.
- Lesson 10's Inventory card includes SOQ, which was only in its snapshot before.
- When the container is stopped for an update, connected users see a notice, running simulations pause
  and are saved, and open pages reload once IMSim is back (#45). The Compose files turn this on.

## Fixed

- A scheduled maintenance countdown reaches every user. Before, each Gunicorn worker kept its own.
- The page unlocks after maintenance ends or is canceled in the final minute. It stayed locked before.
- In phone landscape, Reference and Return to Academy look like buttons (#111), Restart Lesson and
  Light Mode share their row evenly (#112), and all four show a keyboard focus ring again.
- On phones, the Lesson Snapshot lists its values in label and value rows, so column headers no longer
  split in the middle of a word (#122).
- The Lesson Snapshot title lines up with the hint beside it (#123).
- On desktop, Lesson Snapshot headers stay inside their columns. The Service and Position tables stack
  when they don't fit side by side (#125).
- `examples/Example.xlsx` imports. Its usage header was not recognized before.
- An item exactly on its LP is ordered, and orders no longer gain an extra unit or pack from
  floating-point error. In lesson 11, one item becomes due a day earlier.
- The container image no longer includes the `uv` build tool, which carried a vulnerable copy of the
  Rust `zip` package (CVE-2026-115905). The app never used it.
- The container image is about a third smaller, because it no longer stores the packages twice.

## Removed

- The separate days-per-month settings for daily usage, lead time, review cycle and ASQ.

## Upgrading

- To get the update notice, add `stop_grace_period: 120s` and `IMSIM_SHUTDOWN_NOTICE_SECONDS` to an
  existing `docker-compose.yml`. See
  [Update notice](https://github.com/SchmidtCode/IMSim/blob/main/docs/deployment.md#update-notice).
- Sessions saved by earlier releases have no ASQ history yet. An order point ASQ had raised stays
  until the next month-end or settings change, and is then recalculated.
- Saved sessions keep their usage and days per month. Going back to an earlier version afterward
  doesn't: it reads usage as zero from sessions saved by this release.
- Sessions saved before this release keep 30 days per month. Restart the lesson, reset the
  session, or set Days per month to 28 in Global Parameters.
