-- Ephemeral Vision: If you control 4 Forwards or more, Ephemeral Vision gains
-- +3000 power.
return {
    power_grants = {
        { amount = 3000, scale = "self", require = { kind = "Forward", min = 4 } },
    },
}
