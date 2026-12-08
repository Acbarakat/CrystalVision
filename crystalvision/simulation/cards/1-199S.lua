-- Paine: Yuna draws; Rikku activates up to three of your Backups.
return {
    on_enter = function(ctx)
        if ctx:controls_card_name("Yuna") then ctx:draw(1) end
        if ctx:controls_card_name("Rikku") then
            for _, backup in ipairs(ctx:choose_targets({
                kind = "Backup", scope = "mine", count = 3, up_to = true,
            })) do
                backup:activate()
            end
        end
    end,
}
