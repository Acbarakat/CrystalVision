-- Regis (9-080C): When Regis enters the field, you may search for 1 [Category
-- (XV)] Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", category = "XV" })
        if card then ctx:add_to_hand(card) end
    end,
}
