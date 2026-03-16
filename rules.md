# One rule per line.
# Format:
# contains: text to match => category
# contains: text to match && amount > 1000 => category
#
# Matching is case-insensitive for contains checks.
# Supported conditions:
# - contains: some text
# - amount > 1000
# - amount >= 1000
# - amount <= 50
# Combine multiple conditions with &&.
# amount comparisons use the absolute dollar value of the transaction.
# Categories must exist in the active category list.
#
# Examples:
# contains: amazon => shopping
# contains: publix => groceries
# contains: wawa => gas
# contains: netflix => subscriptions
# contains: uber => transportation
# contains: Andrew && amount > 1000 => rent

contains: amazon => shopping
contains: publix => groceries
contains: wawa => gas
contains: uber => transportation
contains: github => subscriptions
contains: Uber *Eats => dining
contains: Sq *Savita => eyebrows
contains: Sq *Michael Liardo => barber
contains: Payment To Genny => Car Maintenance
contains: Andrew && amount > 1000 => rent
