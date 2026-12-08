-- Paine: When Paine enters the field, if you control [Card Name (Yuna)], draw
-- 1 card. / When Paine enters the field, choose up to 3 Backups you control.
-- If you control [Card Name (Rikku)], activate them.
-- The choice is always made; only the activation depends on Rikku.
return {
    on_enter = function(ctx)
        if ctx:controls_card_name("Yuna") then ctx:draw(1) end
        local backups = ctx:choose_targets({
            kind = "Backup", scope = "mine", count = 3, up_to = true,
        })
        if ctx:controls_card_name("Rikku") then
            for _, backup in ipairs(backups) do
                backup:activate()
            end
        end
    end,
}
