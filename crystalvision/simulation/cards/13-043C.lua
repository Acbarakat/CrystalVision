-- Stiltzkin (13-043C): When Stiltzkin enters the field, you may search for 1
-- Forward of cost 1 or Monster of cost 1 and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ cost = { 1 }, any_of = { { kind = "Forward" }, { kind = "Monster" } } })
        if card then ctx:add_to_hand(card) end
    end,
}
