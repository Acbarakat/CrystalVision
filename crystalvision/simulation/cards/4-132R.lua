-- Tonberries (4-132R): When Tonberries enters the field, choose 1 Forward. It
-- loses 2000 power until the end of the turn.
-- Put Tonberries into the Break Zone: Choose 1 Forward. It loses 2000 power
-- until the end of the turn.
-- 《水》, put Tonberries into the Break Zone: Choose 1 Forward. It loses 4000
-- power until the end of the turn.
local FORWARD = { kind = "Forward" }
local function weaken(ctx, amount)
    local target = ctx:choose_target(FORWARD)
    if target then target:gain_power(-amount) end
end

local function stab(cost, amount)
    return {
        cp_cost = cost,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx) weaken(ctx, amount) end,
    }
end

return {
    on_enter = function(ctx) weaken(ctx, 2000) end,
    activated = stab(nil, 2000),
    activated2 = stab({ "Water" }, 4000),
}
