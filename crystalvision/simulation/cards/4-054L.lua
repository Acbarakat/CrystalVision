-- Onion Knight (4-054L): When Onion Knight enters the field or attacks, choose
-- 1 Forward. Deal it 3000 damage.
-- When Onion Knight enters the field, choose 1 [Card Name (Onion Knight)] of
-- any Element except Wind in your Break Zone. Add it to your hand.
-- Job change: Ninja 《S》: Place Onion Knight at the bottom of your deck. If you
-- do so, search for 1 [Card Name (Onion Knight)] with [Job (Sage)] and play it
-- onto the field.
-- A card that could not be played is not a legal find (CR 15.1.1.8.1).
local function playable(ctx, spec)
    local names, elements = {}, {}
    for _, mine in ipairs(ctx:all_matching({ scope = "mine" })) do
        if not mine:card().generic then names[#names + 1] = mine:card_name() end
        for _, element in ipairs({ "Light", "Dark" }) do
            if mine:has_element(element) then elements[#elements + 1] = element end
        end
    end
    spec.exclude_name = names
    spec.exclude_element = elements
    return spec
end

local function zap(ctx)
    local target = ctx:choose_target({ kind = "Forward" })
    if target then target:deal_damage(3000) end
end

return {
    on_enter = zap,
    on_attack = zap,
    -- The second "enters the field" ability, watched on its own entry.
    character_enter_filter = { name = "Onion Knight", scope = "mine" },
    on_character_enter = function(ctx)
        local entered = ctx:entered()
        if not entered or not entered:is_source() then return end
        local cards = ctx:select_cards({ name = "Onion Knight", exclude_element = "Wind" })
        if cards[1] then ctx:add_to_hand(cards[1]) end
    end,
    activated = {
        special_discard = true,
        on_resolve = function(ctx)
            local source = ctx:source()
            if not source:is_on_field() then return end
            local card = source:card()
            source:put_on_top_of_deck()
            ctx:put_on_bottom_of_deck(card)
            local found = ctx:search(playable(ctx, { kind = "Forward", name = "Onion Knight", job = "Sage" }))
            if found then ctx:play_card(found) end
        end,
    },
}
