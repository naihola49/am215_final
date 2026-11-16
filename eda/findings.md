# EDA findings

Trip files in `data/` hold 5,145,180 rides from October 2025 through October 2026. Counts below use that raw total unless noted. Plots live in `eda/figures/` and are rebuilt by `eda/monthly_rides.py`.

## Monthly volume

Rides follow a seasonal cycle. The calendar month of `started_at` falls from 513,594 in October 2025 to 136,506 in February 2026, then rises to 582,585 in August 2026. August is 4.3 times February. October 2026 (571,583) is back in the same range as October 2025, so the shape repeats across the year.

That supports the assumption that demand has a time structure, at a monthly scale. Hour of week is tested below.

## Where rides start

Start latitude and start longitude are present on every ride. The density maps show each month as a share of that month's rides, so February and August carry the same total ink and the comparison is about place, not volume.

The bright core stays near latitude 42.36, longitude -71.08 in every month. Winter reduces how many rides happen. It does not move where they start. Stations in that core are not behaving like stations on the edge of the system.

The map frame is the central 99.6% of start coordinates (0.2nd to 99.8th percentile). 34,369 starts fall outside that frame and are omitted from the picture only. They remain in the monthly counts.

## Missing values

No field is stored as a blank string, and no start coordinate is zero.

| Field | Missing rows | Share |
| --- | ---: | ---: |
| `ride_id`, `rideable_type`, `started_at`, `ended_at`, `member_casual` | 0 | 0 |
| `start_lat`, `start_lng` | 0 | 0 |
| `start_station_name` and `start_station_id` together | 2,767 | 0.054% |
| `end_lat` and `end_lng` together | 3,286 | 0.064% |
| `end_station_name` | 9,367 | 0.18% |
| `end_station_id` | 10,311 | 0.20% |

Start station name and start station id are missing on the same 2,767 rows, spread across every month in the window (81 in February 2026 to 407 in October 2026). Those rides still have a start time and start coordinates.

End station id is missing on 10,311 rows. Of those, 9,367 are also missing the end station name, and 944 have a name but no id. All 3,286 rows missing end coordinates are among the rows missing an end station id. The other 7,025 rows missing an end station id still have end coordinates.

Two other defects are not nulls. 81 `ride_id` values appear twice, and each pair matches on start time, start station, and start coordinates (162 rows, 81 extra copies). 51 rides have `ended_at` earlier than `started_at`. 57 rides are timestamped in September 2025, outside the October 2025–October 2026 files.

## Processing

Aggregate by the calendar month of `started_at`, not by the file name. A file can contain a ride that started in a neighboring month.

System-wide counts and maps keep rides with a missing station id. Start time and start coordinates are complete, and those plots are not station-level.

The station-hour model needs a start station, so those 2,767 rides come out of the departure counts. We do not assign them to a nearest dock. Stations in the core sit close together, and a guessed station would invent the outcome we are trying to predict.

End station and end coordinates are unused for a departure count. Leave them missing. An arrival or duration model should drop rows that lack the end field it needs, rather than fill them. The 51 negative durations stay in the departure counts and come out of any duration calculation.

Drop the second copy of each duplicated `ride_id` (81 rows). Drop the 57 starts outside October 2025–October 2026 so a partial month is not treated as a month of service.

The monthly script already drops those 57 starts. It does not yet drop duplicate ride ids, because the duplicate pair shares the same start month and the monthly total moves by 81 rides. Station-level aggregation should apply the full set of rules above.

## Assumption checks

`eda/test_assumptions.py` rebuilds these checks. It drops duplicate ride ids, rides with no start station, and starts outside October 2025–October 2026, then counts departures by station and hour, including hours with zero departures. Stations with fewer than 500 rides or a span shorter than 60 days are left out: 588 of 635 stations remain. A neighbor is another tested station within 500 m. The figure is `eda/figures/assumption_tests.png`.

**Time explains a real slice of hourly demand, and the weekly shape is stable.** Inside a station, calendar month alone accounts for a median 5% of hourly variance. Hour of week accounts for a median 23%. Restricting to 7:00–19:00, hour of week still accounts for a median 13%, so the fit is not only “nights are quiet.” Month and hour of week together account for a median 30% (90th percentile 51%). Most hour-to-hour variation is still outside that calendar pattern. The weekly profile in the first half of a station’s record matches the second half closely: median correlation 0.84 across 579 stations, and the 10th percentile is still 0.51. A changed commute or a blockage is a lower-tail event, not the typical station.

**Nearby stations add some information beyond the clock, in the same hour.** 490 stations have at least one neighbor within 500 m (median 3). Raw hourly counts correlate with the neighbor average at a median 0.48. After subtracting the month and hour-of-week pattern, the median correlation is 0.21 (90th percentile 0.43). The previous hour is a bit weaker (median 0.18), so the neighbor signal is not mainly a lag. Part of the raw correlation repeats the shared schedule. Part of it is extra, and it shows up in the current hour.

**Close stations usually have similar rates, with a fat tail of mismatches.** Among 1,137 pairs within 500 m, the busier station’s typical hourly rate is 1.66 times the quieter one at the median. 35% of pairs differ by more than 2×, and 2.6% differ by more than 5×. Demand does not transfer perfectly onto the station next door, and a doubled rate is common enough to matter. It is not the usual case that a station next to a hub has several times the traffic. Residual correlation for these pairs has median 0.15, so the shocks are weakly tied even when the typical rates differ.
