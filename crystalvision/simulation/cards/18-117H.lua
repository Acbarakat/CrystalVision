-- Lightning (18-117H): Haste
-- 《1》: Choose 1 Forward. Dull it. You can only use this ability while
-- Lightning is attacking.
-- 《氷》《雷》: Choose 1 dull Forward. Break it. You can only use this ability while
-- Lightning is attacking.
-- 《1》《ダル》: Your opponent discards 1 card. You can only use this ability during
-- your turn and only once per turn.
local FORWARD = { kind = "Forward" }
local DULL = { kind = "Forward", dull = true }
local function attacking(spec)
    return function(ctx)
        return ctx:source_is_attacker() and ctx:has_target(spec)
    end
end
return {
    keywords = { "Haste" },
    activated = {
        cp_cost = { "any" },
        window = "attack_declaration",
        condition = attacking(FORWARD),
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:dull() end
        end,
    },
    activated2 = {
        cp_cost = { "Ice", "Lightning" },
        window = "attack_declaration",
        condition = attacking(DULL),
        on_resolve = function(ctx)
            local target = ctx:choose_target(DULL)
            if target then target:destroy() end
        end,
    },
    activated3 = {
        cp_cost = { "any" },
        dull_source = true,
        once_per_turn = true,
        turn_only = true,
        on_resolve = function(ctx) ctx:discard_from_hand("opponent", 1) end,
    },
}
