-- Edge: The [Job (Ninja)] and [Card Name (Ninja)] Forwards other than Edge
-- you control gain +1000 power and First Strike.
return {
    power_grants = { { amount = 1000, job = "Ninja", card_name = "Ninja", exclude_self = true } },
    static_grants = {
        { keyword = "First Strike", job = "Ninja", card_name = "Ninja", kind = "Forward", exclude_self = true },
    },
}
