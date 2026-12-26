-- Fat Chocobo (4-064L): When Fat Chocobo enters the field, you may search for
-- 1 [Job (Chocobo)] or [Card Name (Chocobo)] of cost 3 or less and play it
-- onto the field.
-- 《ダル》: Choose 1 [Job (Chocobo)] or [Card Name (Chocobo)]. It gains +2000
-- power until the end of the turn.
local CHOCOBO = { kind = "Character", any_of = { { job = "Chocobo" }, { name = "Chocobo" } } }

-- A card that could not be played is not a legal find (CR 15.1.1.8.1): a
-- name you already control, a second Light or Dark Character, or a Backup
-- while you control 5.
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
    if #ctx:all_matching({ kind = "Backup", scope = "mine" }) >= 5 then
        spec.any_of = {
            { kind = "Forward", any_of = spec.any_of },
            { kind = "Monster", any_of = spec.any_of },
        }
    end
    return spec
end

return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search(playable(ctx, {
            kind = "Character", max_cost = 3, any_of = CHOCOBO.any_of,
        }))
        if card then ctx:play_card(card) end
    end,
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(CHOCOBO) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(CHOCOBO)
            if target then target:gain_power(2000) end
        end,
    },
}
