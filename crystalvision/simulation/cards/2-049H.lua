-- Asura: Select 1 of the 3 following actions. "Choose up to 2 Forwards.
-- Activate them." "Choose up to 5 Backups. Activate them." "Choose 1
-- Character card of cost 2 or less in your Break Zone. Add it to your hand."
local MODES = {
    "Choose up to 2 Forwards. Activate them.",
    "Choose up to 5 Backups. Activate them.",
    "Choose 1 Character card of cost 2 or less in your Break Zone. Add it to your hand.",
}

return {
    on_play = function(ctx)
        -- Modes 1 and 2 choose "up to" N (zero is legal); mode 3 needs a card.
        local mode = ctx:select_mode(MODES, {
            true,
            true,
            ctx:has_break_zone_card({ type = "Character", max_cost = 2 }),
        })
        if mode == 1 then
            for _, target in ipairs(ctx:choose_targets({ kind = "Forward", count = 2, up_to = true })) do
                target:activate()
            end
        elseif mode == 2 then
            for _, target in ipairs(ctx:choose_targets({ kind = "Backup", count = 5, up_to = true })) do
                target:activate()
            end
        elseif mode == 3 then
            ctx:return_card_from_break_zone({ type = "Character", max_cost = 2 })
        end
    end,
}
