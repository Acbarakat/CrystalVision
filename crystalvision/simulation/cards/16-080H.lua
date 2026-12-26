-- Madam Edel (16-080H): The [Job (Morze's Soiree Member)] you control gain "If
-- this Character is dealt damage by your opponent's Summons or abilities, the
-- damage becomes 0 instead." and "This Character cannot be broken by opposing
-- Summons or abilities that don't deal damage."
-- When Madam Edel enters the field, choose 1 [Job (Morze's Soiree Member)] in
-- your Break Zone. Play it onto the field.
-- BLOCKED (not scripted): the [Job (Morze's Soiree Member)] grants against your
-- opponent's Summons and abilities (needs an opponent key on damage_received
-- rows and a job key on effect_protection rows)
return {
    on_enter = function(ctx)
        local held = {}
        for _, mine in ipairs(ctx:all_matching({ scope = "mine" })) do
            if not mine:card().generic then held[#held + 1] = mine:card_name() end
        end
        local cards = ctx:select_cards({ kind = "Character", job = "Morze's Soiree Member", exclude_name = held })
        if cards[1] then ctx:play_card(cards[1]) end
    end,
}
