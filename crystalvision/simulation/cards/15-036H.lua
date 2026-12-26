-- Celes (15-036H): When Celes enters the field, select 1 of the 2 following
-- actions.
-- "Search for 1 [Card Name (Locke)] and add it to your hand." "Your opponent
-- discards 1 card from their hand."
-- When 1 or more [Category (VI)] Forwards you control form a party and attack,
-- select 1 of the 2 following actions.
-- "Choose up to 2 Characters. Freeze them." "Choose 1 [Category (VI)]
-- Character in your Break Zone. Add it to your hand."
local VI = { kind = "Character", category = "VI" }
return {
    on_enter = function(ctx)
        local mode = ctx:select_mode({
            "Search for 1 Card Name Locke and add it to your hand.",
            "Your opponent discards 1 card from their hand.",
        })
        if mode == 1 then
            local card = ctx:search({ name = "Locke" })
            if card then ctx:add_to_hand(card) end
        elseif mode == 2 then
            ctx:discard_from_hand("opponent", 1)
        end
    end,
    global_attack = true,
    on_attack = function(ctx)
        if not ctx:is_party_attack() then return end
        local first
        for _, member in ipairs(ctx:party_members()) do
            if not first and ctx:count_cards({ member:card() }, VI) == 1 then first = member end
        end
        -- Each member raises an attack event; act on the first VI member only.
        if not first or not first:same_as(ctx:attacked_forward()) then return end
        local mode = ctx:select_mode({
            "Choose up to 2 Characters. Freeze them.",
            "Choose 1 Category VI Character in your Break Zone. Add it to your hand.",
        }, { true, ctx:has_card(VI) })
        if mode == 1 then
            for _, target in ipairs(ctx:choose_targets({ kind = "Character", count = 2, up_to = true })) do
                target:freeze()
            end
        elseif mode == 2 then
            local cards = ctx:select_cards(VI)
            if cards[1] then ctx:add_to_hand(cards[1]) end
        end
    end,
}
