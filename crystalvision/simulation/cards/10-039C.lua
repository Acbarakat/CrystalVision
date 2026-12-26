-- Nag'molada (10-039C): When Nag'molada enters the field, you may search for 1
-- Monster and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Monster" })
        if card then ctx:add_to_hand(card) end
    end,
}
