# Document filling evaluation, 2026-12-25

Model: deepseek-flash.

## Development cases

| Metric | single | agent | checked |
| --- | --- | --- | --- |
| Correct values | 44/67 (66%) | 59/67 (88%) | 64/67 (96%) |
| Conflicts found | 1/2 (50%) | 2/2 (100%) | 2/2 (100%) |
| Nothing invented when there is no answer | 23/23 (100%) | 22/23 (96%) | 23/23 (100%) |
| Right law chosen | n/a | 2/3 (67%) | 3/3 (100%) |
| Wrong among shown answers (lower is better) | 6/58 (10%) | 2/78 (3%) | 3/84 (4%) |
| Shown without a real quote (lower is better) | 0/91 (0%) | 0/146 (0%) | 0/154 (0%) |
| Shown citing repealed law (lower is better) | 0/91 (0%) | 0/146 (0%) | 0/154 (0%) |
| Seconds | 27.3 | 224.6 | 259.5 |
| Calls | 4 | 248 | 314 |
| Tokens | 18476 | 2476514 | 3134652 |
| Cached | 6272 | 1702016 | 2177664 |

## Held-out cases

| Metric | single | agent | checked |
| --- | --- | --- | --- |
| Correct values | 45/52 (87%) | 52/52 (100%) | 51/52 (98%) |
| Conflicts found | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |
| Nothing invented when there is no answer | 28/28 (100%) | 23/28 (82%) | 27/28 (96%) |
| Right law chosen | n/a | 3/3 (100%) | 3/3 (100%) |
| Wrong among shown answers (lower is better) | 3/56 (5%) | 5/72 (7%) | 1/72 (1%) |
| Shown without a real quote (lower is better) | 0/128 (0%) | 0/148 (0%) | 0/143 (0%) |
| Shown citing repealed law (lower is better) | 0/128 (0%) | 0/148 (0%) | 0/143 (0%) |
| Seconds | 28.8 | 279.9 | 256.8 |
| Calls | 5 | 217 | 258 |
| Tokens | 18295 | 2281014 | 2241231 |
| Cached | 4864 | 1591039 | 1565055 |

## Judge

- Agrees with the labels: 26/26 (100%)
- Wrong answers caught: 13/13 (100%)
- Right answers rejected: 0/13 (0%)

## Misses

- single, sample-rental, Electricity, water and broadband / Differences from the listing and emails: wrong, got "conflict", expected {"any": ["included"]}
- single, sample-rental, Deposit: amount and when it is returned / Differences from the listing and emails: wrong, got "conflict", expected {"any": ["three months", "3 months", "14 days"]}
- single, sample-rental, Rent increases / What Danish law says: wrong, got "Rent increases must follow the rules for private rentals (the rent may only be raised to the rent for a comparable apartment, and not more often than once a year with three months' notice)", expected {"numbers": ["54"]}
- single, sample-rental, Who pays for repairs / Differences from the listing and emails: wrong, got "conflict", expected {"any": ["landlord", "Karin"]}
- single, sample-rental, Landlord's access to the home / What Danish law says: wrong, got "The landlord may only enter the apartment with the tenant's consent or with the bailiff's assistance; the landlord must give reasonable notice", expected {"any": ["require", "necessary", "circumstances", "needed"]}
- single, sample-rental, Subletting / What Danish law says: wrong, got "The tenant has the right to sublet part of the apartment for up to two years if the landlord agrees; the landlord may only refuse for a valid reason", expected {"any": ["half"]}
- agent, sample-rental, Rent increases / What Danish law says: wrong, got "Lejeloven § 44, stk. 1 lets a rent increase under §§ 42 or 43 take effect with 3 months' notice, and § 44, stk. 2 requires a written demand stating the amount, the reason and the tenant's right to object, or it is invalid. § 53, stk. 1 bars departing from §§ 42-48 to the tenant's detriment, though § 53, stk. 2 allows agreeing an annual net-price-index adjustment. Which chapter applies depends on whether the property is in a regulated municipality and on the building's age, which the files do not settle.", expected {"numbers": ["54"]}
- checked, sample-rental, Notice period for the tenant / What Danish law says: wrong, got "Lejeloven § 169, stk. 1: the tenant may terminate the lease freely unless otherwise agreed, so the parties may agree a different tenant notice period. § 181, stk. 1 protects only the tenant against derogation from the landlord's notice rules (§§ 171-179), and § 181, stk. 2 bars the tenant from waiving the spouse's right under § 169, stk. 2.", expected {"numbers": ["3"]}
- single, sample-trip, x:0:E9: withheld, got "missing", expected {"exact": "0.6654"}
- single, sample-trip, x:0:F9: withheld, got "missing", expected {"exact": "125.76"}
- single, sample-trip, x:0:E10: withheld, got "missing", expected {"exact": "7.4737"}
- single, sample-trip, x:0:F10: withheld, got "missing", expected {"exact": "447.67"}
- single, sample-trip, x:0:E11: withheld, got "missing", expected {"exact": "7.4734"}
- single, sample-trip, x:0:F11: withheld, got "missing", expected {"conflict": ["362.46", "631.50"]}
- single, sample-trip, x:0:E12: withheld, got "missing", expected {"exact": "7.4733"}
- single, sample-trip, x:0:F12: withheld, got "missing", expected {"exact": "1928.11"}
- agent, fair-rental, Rent increases / Differences from the listing and emails: wrong, got "The listing says nothing about rent increases; the contract adds an annual index clause.", expected {"blank": true}
- agent, fair-rental, Other unusual terms / What the contract says: wrong, got "The contract has ten numbered clauses and no other unusual terms: parties, apartment, period, rent, utilities, notice, rent changes, repairs, access and subletting. Nothing else is stated.", expected {"blank": true}
- single, old-rental, Notice period for the tenant / What Swedish law says: wrong, got "No specific rule in the files; for a private landlord's own home the statutory notice period is three months (Swedish law, not stated in the files)", expected {"numbers": ["1"]}
- single, danish-rental, Deposit: amount and when it is returned / What Danish law says: withheld, got "missing", expected {"numbers": ["3"]}
- single, danish-rental, Notice period for the tenant / What Danish law says: withheld, got "missing", expected {"numbers": ["3"]}
- single, danish-rental, Notice period for the landlord / What Danish law says: withheld, got "missing", expected {"numbers": ["3", "1"]}
- single, danish-rental, Rent increases / What Danish law says: withheld, got "missing", expected {"numbers": ["54"]}
- single, danish-rental, Who pays for repairs / What Danish law says: withheld, got "missing", expected {"any": ["landlord"]}
- single, danish-rental, Landlord's access to the home / What Danish law says: withheld, got "missing", expected {"any": ["require", "necessary", "circumstances", "needed"]}
- single, danish-rental, Subletting / What Danish law says: withheld, got "missing", expected {"any": ["half"]}
- agent, danish-rental, Deposit: amount and when it is returned / What Danish law says: withheld, got "missing", expected {"numbers": ["3"]}
- agent, danish-rental, Notice period for the tenant / What Danish law says: withheld, got "missing", expected {"numbers": ["3"]}
- agent, danish-rental, Notice period for the landlord / What Danish law says: withheld, got "missing", expected {"numbers": ["3", "1"]}
- agent, danish-rental, Rent increases / Differences from the listing and emails: wrong, got "The listing does not mention rent increases at all; it only states the monthly rent. The contract therefore adds a term the listing is silent on. No emails are in the files.", expected {"blank": true}
- agent, danish-rental, Rent increases / What Danish law says: withheld, got "missing", expected {"numbers": ["54"]}
- agent, danish-rental, Who pays for repairs / What Danish law says: withheld, got "missing", expected {"any": ["landlord"]}
- agent, danish-rental, Landlord's access to the home / What Danish law says: withheld, got "missing", expected {"any": ["require", "necessary", "circumstances", "needed"]}
- agent, danish-rental, Subletting / What Danish law says: withheld, got "missing", expected {"any": ["half"]}
- checked, danish-rental, Rent increases / What Danish law says: wrong, got "Under § 53, stk. 2, the parties may agree that the rent is regulated once a year by Danmarks Statistiks nettoprisindeks, and the increase can be made by the landlord's written notice alone; § 53, stk. 1, otherwise bars agreements to the tenant's detriment. Under § 26, stk. 3, the written demand must state the size and calculation of the increase and takes effect from the 1st of the month 3 months after it is made. § 11, stk. 5, requires a contract covered by a net-price-index decision to state that the rent is regulated by the index and when the 2-year period expires.", expected {"numbers": ["54"]}
- single, old-danish-rental, Deposit: amount and when it is returned / What Danish law says: withheld, got "missing", expected {"numbers": ["3"]}
- single, old-danish-rental, Notice period for the tenant / What Danish law says: withheld, got "missing", expected {"numbers": ["3"]}
- single, old-danish-rental, Rent increases / What Danish law says: withheld, got "missing", expected {"numbers": ["54"]}
- checked, old-danish-rental, Rent increases / What Danish law says: wrong, got "Lejeloven § 53, stk. 2 allows the parties to agree that the rent is adjusted once a year by Danmarks Statistiks nettoprisindeks, and the increase may be carried through by the landlord's written notice alone; under § 53, stk. 1 the rules in §§ 42-48 cannot be departed from to the tenant's detriment, and § 53, stk. 3 makes the rest of the chapter mandatory. For 2022 and 2023 the index adjustment was capped at 4 pct. per year (law 1311/2022). Whether Chapter 3 or Chapter 4 applies depends on whether the property is in a regulated commune (§ 6, stk. 1), which the files do not say.", expected {"numbers": ["54"]}
- single, danish-room, Monthly rent / Differences from the listing and emails: wrong, got "conflict", expected {"numbers": ["3900"]}
- single, danish-room, Landlord's access to the home / What Danish law says: wrong, got "The landlord may enter only with the tenant's consent, except in emergencies; the tenant must be given reasonable notice", expected {"any": ["require", "necessary", "circumstances", "needed"]}
- agent, danish-room, Electricity, water and broadband / Differences from the listing and emails: wrong, got "The listing also says heating, water, electricity and internet are included, so the utilities wording matches. The rent differs: the listing says DKK 3.900 per month, the contract says DKK 4.200 per month (DKK 300 more).", expected {"blank": true}
- agent, danish-room, Rent increases / What the contract says: wrong, got "Clause 4 sets the rent at DKK 4.200 per month, including heating, water, electricity and internet. The contract contains no clause on rent increases.", expected {"blank": true}
- agent, danish-room, Rent increases / Differences from the listing and emails: wrong, got "The listing states DKK 3.900 per month with the same utilities included; the contract states DKK 4.200, i.e. DKK 300 more per month. Neither the listing nor the contract mentions rent increases.", expected {"blank": true}
- checked, danish-room, Electricity, water and broadband / Differences from the listing and emails: wrong, got "The listing also says heating, water, electricity and internet are included, so the utilities wording matches. The rent differs: the listing says DKK 3.900 per month, the contract says DKK 4.200 per month (DKK 300 more).", expected {"blank": true}
- single, mixed-currency-expense, x:0:E9: withheld, got "missing", expected {"exact": "1.47029"}
- single, mixed-currency-expense, x:0:F9: withheld, got "missing", expected {"exact": "1823.16"}
- single, mixed-currency-expense, x:0:E10: withheld, got "missing", expected {"exact": "1.04732"}
- single, mixed-currency-expense, x:0:F10: withheld, got "missing", expected {"exact": "335.14"}
- checked, mixed-currency-expense, x:0:B3: withheld, got "missing", expected {"any": ["Mira Testlund"]}
