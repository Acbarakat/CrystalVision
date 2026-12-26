-- Magissa (12-017H): 《0》: Search for 1 Fire Forward of cost 3 and play it onto
-- the field. You can only use this ability if Magissa has received 4000 damage
-- or more and only once per turn.
return {
    activated = {
        once_per_turn = true,
        condition = function(ctx) return ctx:source():damage() >= 4000 end,
        on_resolve = function(ctx)
            -- Only a card that can be played is a legal find (CR 15.1.1.8.1).
            local held = {}
            for _, mine in ipairs(ctx:all_matching({ scope = "mine" })) do
                if not mine:card().generic then held[#held + 1] = mine:card_name() end
            end
            local card = ctx:search({ kind = "Forward", element = "Fire", cost = { 3 }, exclude_name = held })
            if card then ctx:play_card(card) end
        end,
    },
}
