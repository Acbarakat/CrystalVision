-- Eiko (14-099C): When Eiko enters the field, you may search for 1 Summon and
-- put it into the Break Zone.
-- 《水》《1》《ダル》, put Eiko into the Break Zone: Choose 1 Summon in your Break
-- Zone. Add it to your hand.
local SUMMON = { kind = "Summon" }
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search(SUMMON)
        if card then ctx:put_card_in_break_zone(card) end
    end,
    activated = {
        cp_cost = { "Water", "any" },
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_card(SUMMON) end,
        on_resolve = function(ctx) ctx:return_card_from_break_zone({ type = "Summon" }) end,
    },
}
