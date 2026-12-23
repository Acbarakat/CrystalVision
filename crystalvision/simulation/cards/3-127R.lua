-- Eiko (3-127R): When Eiko enters the field, you may search for 1 [Category
-- (IX)] Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", category = "IX" })
        if card then ctx:add_to_hand(card) end
    end,
}
