-- Goblin (17-007C): When Goblin enters the field, you may search for 1 [Job
-- (Goblin)] and add it to your hand.
-- 《ダル》, put Goblin into the Break Zone: Choose 1 Forward. Deal it 3000 damage.
local FORWARD = { kind = "Forward" }
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ job = "Goblin" })
        if card then ctx:add_to_hand(card) end
    end,
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(3000) end
        end,
    },
}
