-- Nero: If you control [Card Name (Weiss)], Nero gains +1000 power. When Nero
-- blocks or is blocked, choose 1 Forward. Freeze it.
local function freeze(ctx)
    local target = ctx:choose_target({ kind = "Forward" })
    if target then target:freeze() end
end
return {
    power_grants = { { amount = 1000, scale = "self", control_name = "Weiss" } },
    on_block = freeze,
    on_blocked = freeze,
}
