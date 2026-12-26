-- Noctis (12-121R): When Noctis enters the field, choose 1 [Category (XV)]
-- Forward other than [Card Name (Noctis)] in your Break Zone. Add it to your
-- hand.
-- When Noctis forms a party and attacks, until the end of the turn, all the
-- Forwards you control gain +2000 power and Haste.
return {
    on_enter = function(ctx)
        local cards = ctx:select_cards({ kind = "Forward", category = "XV", exclude_name = "Noctis" })
        if cards[1] then ctx:add_to_hand(cards[1]) end
    end,
    on_attack = function(ctx)
        if not ctx:is_party_attack() then return end
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine", snapshot = true })) do
            forward:gain_power(2000)
            forward:grant_keyword("Haste")
        end
    end,
}
