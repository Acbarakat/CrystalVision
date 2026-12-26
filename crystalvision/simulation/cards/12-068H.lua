-- Fenrir (12-068H): Select up to 2 of the 4 following actions.
-- "Choose 1 Light Forward or Dark Forward. Break it."
-- "Choose 1 Backup of cost 4 or more. Break it."
-- "Choose 1 Monster. Break it."
-- "Choose 1 Earth Forward of cost 2 in your Break Zone. Play it onto the field
-- dull."
local LIGHT_DARK = { kind = "Forward", element = { "Light", "Dark" } }
local BACKUP = { kind = "Backup", min_cost = 4 }
local MONSTER = { kind = "Monster" }
local EARTH = { kind = "Forward", element = "Earth", cost = { 2 } }
local LABELS = {
    "Break a Light or Dark Forward.",
    "Break a Backup of cost 4 or more.",
    "Break a Monster.",
    "Play an Earth Forward of cost 2 from your Break Zone dull.",
    "No further action.",
}
return {
    on_play = function(ctx)
        local available = {
            ctx:has_target(LIGHT_DARK), ctx:has_target(BACKUP),
            ctx:has_target(MONSTER), ctx:has_card(EARTH), false,
        }
        -- Actions are selected as the Summon is cast, then done in printed order.
        local selected = {}
        local first = ctx:select_mode(LABELS, available)
        if first == 0 then return end
        selected[first] = true
        available[first] = false
        available[5] = true
        local second = ctx:select_mode(LABELS, available)
        selected[second] = true
        local targets = {}
        if selected[1] then targets[1] = ctx:choose_target(LIGHT_DARK) end
        if selected[2] then targets[2] = ctx:choose_target(BACKUP) end
        if selected[3] then targets[3] = ctx:choose_target(MONSTER) end
        for index = 1, 3 do
            if targets[index] then targets[index]:destroy() end
        end
        if selected[4] then
            local cards = ctx:select_cards(EARTH)
            if cards[1] then ctx:play_card(cards[1], true) end
        end
    end,
}
