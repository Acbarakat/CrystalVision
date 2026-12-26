-- Gestahlian Empire Cid (4-026H): When Gestahlian Empire Cid enters the
-- field, you may search for 1 [Category (VI)] Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", category = "VI" })
        if card then ctx:add_to_hand(card) end
    end,
}
