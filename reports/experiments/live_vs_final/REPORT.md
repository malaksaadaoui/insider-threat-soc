# Live vs final scores

Days replayed: 12 (the days with the most model alerts). Ruler: the trained model's own (generic) scale.

| cut | events | same alert decision | live alert, final not | final alert, live not | largest surprise difference | events with difference > 0.01 |
|---|---|---|---|---|---|---|
| 12:00 | 789 | 766 | 22 | 1 | 3.1808 | 741 |
| 15:00 | 1328 | 1294 | 30 | 4 | 3.7361 | 1208 |
| 24:00 | 2438 | 2408 | 23 | 7 | 3.1225 | 2145 |

Nightly calculation vs stored scores (made in larger batches): 2563 events, same alert decision for 2513, surprise difference > 0.01 for 2067, largest 4.134.

Reading: the 24:00 row has all the events of the day but no volume event (its only difference with the night).
The 12:00 and 15:00 rows show what changes when the later events of the day do not exist yet.
