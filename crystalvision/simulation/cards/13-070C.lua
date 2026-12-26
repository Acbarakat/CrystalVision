-- Delusory Warlock (13-070C): The cost required to cast your Lightning [Card
-- Name (Exdeath)] Forward is reduced by 1 (it cannot become 0).
-- When Delusory Warlock enters the field, you may search for 1 [Job (Manikin)]
-- other than Lightning and add it to your hand.
-- BLOCKED (not scripted): "The cost required to cast your Lightning [Card Name
-- (Exdeath)] Forward is reduced by 1" (play_cost_reduction rows need an element
-- key)
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ job = "Manikin", exclude_element = "Lightning" })
        if card then ctx:add_to_hand(card) end
    end,
}
