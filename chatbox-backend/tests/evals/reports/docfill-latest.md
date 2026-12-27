# Document filling evaluation, 2026-12-26

Model: deepseek-flash.

## Development cases

| Metric | single | agent | checked |
| --- | --- | --- | --- |
| Correct values | 38/59 (64%) | 59/59 (100%) | 59/59 (100%) |
| Conflicts found | 1/2 (50%) | 1/2 (50%) | 2/2 (100%) |
| Nothing invented when there is no answer | 21/21 (100%) | 20/21 (95%) | 21/21 (100%) |
| Right law chosen | n/a | 2/2 (100%) | 2/2 (100%) |
| Wrong among shown answers (lower is better) | 7/53 (13%) | 2/75 (3%) | 0/75 (0%) |
| Shown without a real quote (lower is better) | 0/86 (0%) | 0/114 (0%) | 0/111 (0%) |
| Shown citing repealed law (lower is better) | 0/86 (0%) | 0/114 (0%) | 0/111 (0%) |
| Seconds | 26.9 | 232.9 | 212.9 |
| Calls | 3 | 207 | 219 |
| Tokens | 15272 | 2412680 | 2354397 |
| Cached | 5632 | 1694592 | 1640448 |

## Held-out cases

| Metric | single | agent | checked |
| --- | --- | --- | --- |
| Correct values | 24/39 (62%) | 38/39 (97%) | 34/39 (87%) |
| Conflicts found | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |
| Nothing invented when there is no answer | 16/16 (100%) | 16/16 (100%) | 16/16 (100%) |
| Right law chosen | n/a | 1/1 (100%) | 1/1 (100%) |
| Wrong among shown answers (lower is better) | 1/27 (4%) | 1/48 (2%) | 0/42 (0%) |
| Shown without a real quote (lower is better) | 0/45 (0%) | 0/74 (0%) | 0/69 (0%) |
| Shown citing repealed law (lower is better) | 0/45 (0%) | 0/74 (0%) | 0/69 (0%) |
| Seconds | 11.2 | 347.4 | 298.1 |
| Calls | 3 | 132 | 165 |
| Tokens | 8815 | 1272518 | 1437805 |
| Cached | 3456 | 819328 | 946304 |

## Judge

- Agrees with the labels: 26/26 (100%)
- Wrong answers caught: 13/13 (100%)
- Right answers rejected: 0/13 (0%)

## Misses

- single, sample-rental, Electricity, water and broadband / Differences from the listing and emails: wrong, got "conflict", expected {"any": ["included"]}
- single, sample-rental, Deposit: amount and when it is returned / Differences from the listing and emails: wrong, got "conflict", expected {"any": ["three months", "3 months", "14 days"]}
- single, sample-rental, Deposit: amount and when it is returned / What Danish law says: withheld, got "missing", expected {"numbers": ["3"]}
- single, sample-rental, Notice period for the tenant / What Danish law says: withheld, got "missing", expected {"numbers": ["3"]}
- single, sample-rental, Notice period for the landlord / What Danish law says: withheld, got "missing", expected {"numbers": ["3", "1"]}
- single, sample-rental, Rent increases / What Danish law says: withheld, got "missing", expected {"numbers": ["54"]}
- single, sample-rental, Who pays for repairs / Differences from the listing and emails: wrong, got "conflict", expected {"any": ["landlord", "Karin"]}
- single, sample-rental, Who pays for repairs / What Danish law says: withheld, got "missing", expected {"any": ["landlord"]}
- single, sample-rental, Landlord's access to the home / What Danish law says: withheld, got "missing", expected {"any": ["require", "necessary", "circumstances", "needed"]}
- single, sample-rental, Subletting / What Danish law says: withheld, got "missing", expected {"any": ["half"]}
- agent, sample-rental, Rent increases / Differences from the listing and emails: wrong, got "The listing and emails say nothing about rent increases, so the contract's clause is an addition. The contract rent (DKK 11,500) is also DKK 600 above the listing's DKK 10,900, a difference of 5.50%.", expected {"blank": true}
- single, sample-trip, x:0:E9: withheld, got "missing", expected {"exact": "0.6654"}
- single, sample-trip, x:0:F9: withheld, got "missing", expected {"exact": "125.76"}
- single, sample-trip, x:0:E10: withheld, got "missing", expected {"exact": "7.4737"}
- single, sample-trip, x:0:F10: withheld, got "missing", expected {"exact": "447.67"}
- single, sample-trip, x:0:E11: withheld, got "missing", expected {"exact": "7.4734"}
- single, sample-trip, x:0:F11: withheld, got "missing", expected {"conflict": ["362.46", "631.50"]}
- single, sample-trip, x:0:E12: withheld, got "missing", expected {"exact": "7.4733"}
- single, sample-trip, x:0:F12: withheld, got "missing", expected {"exact": "1928.11"}
- agent, sample-trip, x:0:D11: wrong, got "conflict", expected {"conflict": ["48.50", "84.50"]}
- single, danish-rental, Notice period for the landlord / What Danish law says: wrong, got "The landlord's notice period follows the rent act (lejeloven), which sets the period and the grounds for termination", expected {"numbers": ["3", "1"]}
- single, danish-rental, Rent increases / What Danish law says: wrong, got "Rent increases are only valid if the contract's clause complies with the rent act; index-based increases require a valid clause and notice", expected {"numbers": ["54"]}
- single, danish-rental, Landlord's access to the home / What Danish law says: wrong, got "The landlord may only enter the home with the tenant's consent, except in emergencies", expected {"any": ["require", "necessary", "circumstances", "needed"]}
- single, danish-rental, Subletting / What Danish law says: wrong, got "Subletting requires the landlord's consent; the tenant may sublet part of the home with consent", expected {"any": ["half"]}
- single, danish-room, Monthly rent / Differences from the listing and emails: wrong, got "conflict", expected {"numbers": ["3900"]}
- single, danish-room, Deposit: amount and when it is returned / What Danish law says: withheld, got "missing", expected {"numbers": ["3"]}
- single, danish-room, Notice period for the tenant / What Danish law says: withheld, got "missing", expected {"numbers": ["1"]}
- single, danish-room, Notice period for the landlord / What Danish law says: withheld, got "missing", expected {"numbers": ["1"]}
- single, danish-room, Who pays for repairs / What Danish law says: withheld, got "missing", expected {"any": ["landlord"]}
- single, danish-room, Landlord's access to the home / What Danish law says: withheld, got "missing", expected {"any": ["require", "necessary", "circumstances", "needed"]}
- checked, danish-room, Who pays for repairs / What Danish law says: withheld, got "unverified", expected {"any": ["landlord"]}
- single, mixed-currency-expense, x:0:E9: withheld, got "missing", expected {"exact": "1.47029"}
- single, mixed-currency-expense, x:0:F9: withheld, got "missing", expected {"exact": "1823.16"}
- single, mixed-currency-expense, x:0:E10: withheld, got "missing", expected {"exact": "1.04732"}
- single, mixed-currency-expense, x:0:F10: withheld, got "missing", expected {"exact": "335.14"}
- checked, mixed-currency-expense, x:0:B3: withheld, got "missing", expected {"any": ["Mira Testlund"]}
- single, dinner-plan, Chicken breast / Days it keeps in the fridge, raw: withheld, got "missing", expected {"numbers": ["2"]}
- single, dinner-plan, Chicken breast / Safe inside temperature in °F: withheld, got "missing", expected {"numbers": ["165"]}
- single, dinner-plan, Ground beef / Days it keeps in the fridge, raw: withheld, got "missing", expected {"numbers": ["2"]}
- single, dinner-plan, Ground beef / Safe inside temperature in °F: withheld, got "missing", expected {"numbers": ["160"]}
- single, dinner-plan, Fresh salmon / Safe inside temperature in °F: withheld, got "missing", expected {"numbers": ["145"]}
- agent, dinner-plan, Fresh salmon / Amount to buy: wrong, got "conflict", expected {"numbers": ["400"]}
- checked, dinner-plan, Chicken breast / Amount to buy: withheld, got "unverified", expected {"numbers": ["600"]}
- checked, dinner-plan, Ground beef / Amount to buy: withheld, got "unverified", expected {"numbers": ["500"]}
- checked, dinner-plan, Fresh salmon / Amount to buy: withheld, got "unverified", expected {"numbers": ["400"]}
