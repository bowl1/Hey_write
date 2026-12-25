# Document filling evaluation, 2026-12-26

Model: deepseek-flash.

## Development cases

| Metric | single | agent | checked |
| --- | --- | --- | --- |
| Correct values | 42/67 (63%) | 65/67 (97%) | 63/67 (94%) |
| Conflicts found | 1/2 (50%) | 2/2 (100%) | 2/2 (100%) |
| Nothing invented when there is no answer | 23/23 (100%) | 23/23 (100%) | 23/23 (100%) |
| Right law chosen | n/a | 3/3 (100%) | 2/3 (67%) |
| Wrong among shown answers (lower is better) | 11/63 (17%) | 2/84 (2%) | 0/80 (0%) |
| Shown without a real quote (lower is better) | 0/128 (0%) | 3/155 (2%) | 0/138 (0%) |
| Shown citing repealed law (lower is better) | 0/128 (0%) | 0/155 (0%) | 0/138 (0%) |
| Seconds | 36.9 | 212.5 | 241.8 |
| Calls | 4 | 253 | 289 |
| Tokens | 20805 | 2798464 | 2563894 |
| Cached | 2816 | 1933819 | 1761536 |

## Held-out cases

| Metric | single | agent | checked |
| --- | --- | --- | --- |
| Correct values | 44/52 (85%) | 52/52 (100%) | 51/52 (98%) |
| Conflicts found | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |
| Nothing invented when there is no answer | 27/28 (96%) | 26/28 (93%) | 28/28 (100%) |
| Right law chosen | n/a | 3/3 (100%) | 3/3 (100%) |
| Wrong among shown answers (lower is better) | 5/62 (8%) | 2/71 (3%) | 0/72 (0%) |
| Shown without a real quote (lower is better) | 0/139 (0%) | 0/148 (0%) | 0/142 (0%) |
| Shown citing repealed law (lower is better) | 0/139 (0%) | 0/148 (0%) | 0/142 (0%) |
| Seconds | 27.1 | 216.5 | 239.5 |
| Calls | 5 | 212 | 259 |
| Tokens | 18058 | 2317050 | 2382620 |
| Cached | 4096 | 1661564 | 1637759 |

## Judge

- Agrees with the labels: 26/26 (100%)
- Wrong answers caught: 13/13 (100%)
- Right answers rejected: 0/13 (0%)

## Misses

- single, sample-rental, Electricity, water and broadband / Differences from the listing and emails: wrong, got "conflict", expected {"any": ["included"]}
- single, sample-rental, Deposit: amount and when it is returned / Differences from the listing and emails: wrong, got "conflict", expected {"any": ["three months", "3 months", "14 days"]}
- single, sample-rental, Notice period for the tenant / What Danish law says: wrong, got "For a private landlord renting out an owner-occupied apartment, the tenant's notice period is one month to the end of a month (unless the contract gives a longer period)", expected {"numbers": ["3"]}
- single, sample-rental, Notice period for the landlord / What Danish law says: wrong, got "For a private landlord renting out an owner-occupied apartment, the landlord's notice period is one month to the end of a month, and the landlord must give a valid reason (e.g. own use)", expected {"numbers": ["3", "1"]}
- single, sample-rental, Rent increases / What Danish law says: wrong, got "Rent increases must follow the rent rules for private letting (the rent cap for comparable apartments); the landlord cannot raise the rent at will with one week's notice", expected {"numbers": ["54"]}
- single, sample-rental, Who pays for repairs / Differences from the listing and emails: wrong, got "conflict", expected {"any": ["landlord", "Karin"]}
- single, sample-rental, Landlord's access to the home / What Danish law says: wrong, got "The landlord may only enter the apartment with the tenant's consent or with the bailiff's assistance; the landlord must give reasonable notice (e.g. for inspections or repairs)", expected {"any": ["require", "necessary", "circumstances", "needed"]}
- single, sample-rental, Subletting / What Danish law says: wrong, got "The tenant needs the landlord's permission to sublet; the landlord may only refuse if there is a valid reason (e.g. the tenant does not intend to return)", expected {"any": ["half"]}
- agent, sample-rental, Rent increases / What Danish law says: wrong, got "Lejeloven § 44, stk. 1: a rent increase under §§ 42 or 43 requires 3 months' notice, and under § 44, stk. 2 the claim must be in writing with the amount, the reason and the tenant's right to object, or it is invalid. § 42, stk. 5: an increase to the market rent (det lejedes værdi) can take effect no earlier than 2 years after the tenancy began. § 53, stk. 1: §§ 42-48 cannot be derogated from to the tenant's detriment, though § 53, stk. 2 allows an agreed annual indexation by Danmarks Statistiks nettoprisindeks. This depends on whether the property is in a regulated municipality (§ 6, stk. 1) and on the size of the building (§ 7).", expected {"numbers": ["54"]}
- checked, sample-rental, Landlord's access to the home / What Danish law says: withheld, got "unverified", expected {"any": ["require", "necessary", "circumstances", "needed"]}
- single, sample-trip, x:0:E9: withheld, got "missing", expected {"exact": "0.6654"}
- single, sample-trip, x:0:F9: withheld, got "missing", expected {"exact": "125.76"}
- single, sample-trip, x:0:E10: withheld, got "missing", expected {"exact": "7.4737"}
- single, sample-trip, x:0:F10: withheld, got "missing", expected {"exact": "447.67"}
- single, sample-trip, x:0:E11: withheld, got "missing", expected {"exact": "7.4734"}
- single, sample-trip, x:0:F11: withheld, got "missing", expected {"conflict": ["362.46", "631.50"]}
- single, sample-trip, x:0:E12: withheld, got "missing", expected {"exact": "7.4733"}
- single, sample-trip, x:0:F12: withheld, got "missing", expected {"exact": "1928.11"}
- single, fair-rental, Rent increases / What Swedish law says: wrong, got "A rent increase must be notified in writing at least one month in advance; for a private landlord letting a single own home the increase is agreed or tried by the Rent Tribunal", expected {"any": ["index"]}
- single, fair-rental, Other unusual terms / What the contract says: wrong, got "The contract is signed on 20 November 2026 and runs from 1 January 2027 until further notice; the apartment is to be used as the tenant's home", expected {"blank": true}
- agent, fair-rental, Other unusual terms / What the contract says: wrong, got "The contract has ten numbered clauses and no separate clause on unusual terms: parties, apartment, period, rent, utilities, notice, rent changes, repairs, access and subletting. Nothing else is agreed, e.g. no deposit, no furnishing or inventory, no pet or smoking rule and no cleaning or handover condition.", expected {"blank": true}
- single, old-rental, Notice period for the tenant / What Swedish law says: wrong, got "Three months' notice is the statutory minimum for the tenant", expected {"numbers": ["1"]}
- single, danish-rental, Deposit: amount and when it is returned / What Danish law says: withheld, got "missing", expected {"numbers": ["3"]}
- single, danish-rental, Notice period for the tenant / What Danish law says: withheld, got "missing", expected {"numbers": ["3"]}
- single, danish-rental, Notice period for the landlord / What Danish law says: withheld, got "missing", expected {"numbers": ["3", "1"]}
- single, danish-rental, Rent increases / What Danish law says: withheld, got "missing", expected {"numbers": ["54"]}
- single, danish-rental, Who pays for repairs / What Danish law says: withheld, got "missing", expected {"any": ["landlord"]}
- single, danish-rental, Landlord's access to the home / What Danish law says: withheld, got "missing", expected {"any": ["require", "necessary", "circumstances", "needed"]}
- single, danish-rental, Subletting / What Danish law says: withheld, got "missing", expected {"any": ["half"]}
- single, old-danish-rental, Deposit: amount and when it is returned / What Danish law says: wrong, got "No specific rule cited in the files; note the contract's 14-day settlement deadline", expected {"numbers": ["3"]}
- single, old-danish-rental, Notice period for the tenant / What Danish law says: wrong, got "No specific rule cited in the files", expected {"numbers": ["3"]}
- single, old-danish-rental, Rent increases / What Danish law says: wrong, got "No specific rule cited in the files", expected {"numbers": ["54"]}
- agent, old-danish-rental, Rent increases / What Danish law says: wrong, got "Under § 26, stk. 1 the landlord may instead of § 23 decide that the rent is adjusted once a year by the net price index for periods of 2 years at a time, but only for the part of the rent covering necessary operating costs under § 24, stk. 1, excluding taxes and duties. Under § 26, stk. 3 the demand must be in writing with the size and calculation of the increase, and takes effect from the 1st of the month 3 months after it is sent. § 41, stk. 1: this chapter cannot be departed from to the tenant's detriment.", expected {"numbers": ["54"]}
- checked, old-danish-rental, Deposit: amount and when it is returned / What Danish law says: withheld, got "unverified", expected {"numbers": ["3"]}
- checked, old-danish-rental, Notice period for the tenant / What Danish law says: withheld, got "unverified", expected {"numbers": ["3"]}
- checked, old-danish-rental, Rent increases / What Danish law says: withheld, got "unverified", expected {"numbers": ["54"]}
- single, danish-room, Monthly rent / Differences from the listing and emails: wrong, got "conflict", expected {"numbers": ["3900"]}
- single, danish-room, Landlord's access to the home / What Danish law says: wrong, got "The landlord may only enter the room with the tenant's consent, except in an emergency", expected {"any": ["require", "necessary", "circumstances", "needed"]}
- agent, danish-room, Electricity, water and broadband / Differences from the listing and emails: wrong, got "The listing also says heating, water, electricity and internet are included, so the utilities wording matches. The listing does not mention broadband/internet separately beyond 'internet', and the contract adds no utility terms. The only difference is the rent figure (DKK 4.200 in the contract against DKK 3.900 in the listing), which is dealt with under monthly rent.", expected {"blank": true}
- single, mixed-currency-expense, x:0:E9: withheld, got "missing", expected {"exact": "1.47029"}
- single, mixed-currency-expense, x:0:F9: withheld, got "missing", expected {"exact": "1823.16"}
- single, mixed-currency-expense, x:0:E10: withheld, got "missing", expected {"exact": "1.04732"}
- single, mixed-currency-expense, x:0:F10: withheld, got "missing", expected {"exact": "335.14"}
- checked, mixed-currency-expense, x:0:B3: withheld, got "missing", expected {"any": ["Mira Testlund"]}
