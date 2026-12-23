-- Ephemeral Summoner (3-125C): When Ephemeral Summoner enters the field, you
-- may search for 1 Water Summon of cost 4 or less and put it on top of your
-- deck.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Summon", element = "Water", max_cost = 4 })
        if card then ctx:put_on_top_of_deck(card) end
    end,
}
