-- Leviathan (14-113R): EX BURST Select up to 2 of the 3 following actions.
-- "Choose 1 Forward opponent controls. Return it to its owner's hand."
-- "Choose 1 Light Forward or Dark Forward. Put it at the top or bottom of its
-- owner's deck."
-- "Choose 1 Water Forward in your Break Zone. Add it to your hand."
-- BLOCKED (not scripted): the "bottom" choice of the second action (needs a
-- put-on-bottom-of-deck method on targets); the card goes to the top.
local OPPOSING = { kind = "Forward", scope = "opponent" }
local LIGHT_DARK = { kind = "Forward", element = { "Light", "Dark" } }
local WATER = { kind = "Forward", element = "Water" }
local LABELS = {
    "Return an opponent's Forward to its owner's hand.",
    "Put a Light or Dark Forward on top of its owner's deck.",
    "Add a Water Forward from your Break Zone to your hand.",
    "No further action.",
}
return {
    on_play = function(ctx)
        local available = {
            ctx:has_target(OPPOSING), ctx:has_target(LIGHT_DARK),
            ctx:has_card(WATER), false,
        }
        local selected = {}
        local first = ctx:select_mode(LABELS, available)
        if first == 0 then return end
        selected[first] = true
        available[first] = false
        available[4] = true
        selected[ctx:select_mode(LABELS, available)] = true
        local bounced, buried
        if selected[1] then bounced = ctx:choose_target(OPPOSING) end
        if selected[2] then buried = ctx:choose_target(LIGHT_DARK) end
        if bounced then bounced:return_to_hand() end
        if buried then buried:put_on_top_of_deck() end
        if selected[3] then
            local cards = ctx:select_cards(WATER)
            if cards[1] then ctx:add_to_hand(cards[1]) end
        end
    end,
}
