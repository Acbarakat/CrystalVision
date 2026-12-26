-- Alexander (4-052C, Summon): EX BURST Select 1 of the 2 following actions.
-- "Choose 1 Monster. Break it." "Choose 1 Backup you control. Activate it.
-- Draw 1 card."
local MONSTER = { kind = "Monster" }
local BACKUP = { kind = "Backup", scope = "mine" }
return {
    on_play = function(ctx)
        local mode = ctx:select_mode(
            { "Break a Monster", "Activate a Backup you control and draw 1 card" },
            { ctx:has_target(MONSTER), ctx:has_target(BACKUP) })
        if mode == 1 then
            local target = ctx:choose_target(MONSTER)
            if target then target:destroy() end
        elseif mode == 2 then
            local target = ctx:choose_target(BACKUP)
            if target then
                target:activate()
                ctx:draw(1)
            end
        end
    end,
}
