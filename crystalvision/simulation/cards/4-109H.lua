-- Hildibrand (4-109H): Manderville Dance 《S》《雷》: Reveal the top card of your
-- deck. If it is a Forward, play it onto the field dull. If not, put it into
-- the Break Zone.
-- A revealed Forward whose name (or Light/Dark) you already control ends in
-- the Break Zone together with that Character (CR 7.7.3, 7.7.5, 12.4.6-7).
-- LIMITATION: in that case its "enters the field" abilities do not trigger.
-- BLOCKED (not scripted): If Hildibrand leaves the field due to your
-- opponent's Summons or abilities, return him to your hand instead. The engine
-- has no leave-the-field replacement that returns a card to its owner's hand.
local function clashes(card, mine)
    if not card.generic and not mine:card().generic and mine:has_name(card.name) then return true end
    for element in python.iter(card.elements) do
        if (element == "Light" or element == "Dark") and mine:has_element(element) then return true end
    end
    return false
end

return {
    activated = {
        cp_cost = { "Lightning" },
        special_discard = true,
        on_resolve = function(ctx)
            local card = ctx:reveal_top(1)[1]
            if not card then return end
            if card.card_type == "Forward" then
                if not ctx:play_card(card, true) then
                    for _, mine in ipairs(ctx:all_matching({ scope = "mine" })) do
                        if clashes(card, mine) then mine:put_in_break_zone() end
                    end
                    ctx:put_card_in_break_zone(card)
                end
            else
                ctx:put_card_in_break_zone(card)
            end
        end,
    },
}
