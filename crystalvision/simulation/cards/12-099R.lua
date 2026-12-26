-- Sarah (FFL) (12-099R): When Sarah (FFL) enters the field, you may search for
-- up to 2 [Category (FFL)] Forwards or [Job (Warrior of Light)] Forwards and
-- add them to your hand.
-- 《ダル》, put Sarah (FFL) into the Break Zone: Choose 1 Forward. Activate it.
local FORWARD = { kind = "Forward" }
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local wanted = {
            kind = "Forward",
            any_of = { { category = "FFL" }, { job = "Warrior of Light" } },
        }
        for _ = 1, 2 do
            local card = ctx:search(wanted)
            if not card then break end
            ctx:add_to_hand(card)
        end
    end,
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:activate() end
        end,
    },
}
