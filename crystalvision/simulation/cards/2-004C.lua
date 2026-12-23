-- Ephemeral Phantom: When your opponent controls 2 or more Forwards,
-- Ephemeral Phantom gains +2000 power.
return {
    power_grants = {
        {
            amount = 2000,
            scale = "self",
            require = { kind = "Forward", scope = "opponent", min = 2 },
        },
    },
}
