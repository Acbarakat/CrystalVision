-- Penelo: If all the Forwards you control have [Job (Sky Pirate)] or
-- [Job (Pirate)], they gain +1000 power.
return {
    power_grants = {
        { amount = 1000, all_forwards = { kind = "Forward", job = { "Sky Pirate", "Pirate" } } },
    },
}
