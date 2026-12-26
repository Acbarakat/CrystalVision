-- Meeth (7-017H): When Meeth enters the field, you may discard 1 card. If you
-- do so, search for 1 Forward of the same cost as the discarded card and add
-- it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:discard_card() then return end
        local zone = ctx:cards({ zone = "break_zone" })
        local card = ctx:search({ kind = "Forward", cost = { zone[#zone].cost } })
        if card then ctx:add_to_hand(card) end
    end,
}
