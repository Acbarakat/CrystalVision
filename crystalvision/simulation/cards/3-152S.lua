-- Garnet (3-152S): When Garnet enters the field, you may search for 1 Water
-- Summon with a cost of 2 or less and cast it without paying the cost. If
-- you do not cast it, put the Summon into the Break Zone.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Summon", element = "Water", max_cost = 2 })
        if not card then return end
        if ctx:may() then
            ctx:cast_free(card)
        else
            ctx:put_card_in_break_zone(card)
        end
    end,
}
